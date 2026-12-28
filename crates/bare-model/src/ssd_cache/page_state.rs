//! Generation-scoped page metadata for the BSSD v2 SSD cache.
//!
//! Each slot carries a monotonically increasing generation. A
//! [`ScopedPageId`] pins a slot to the generation it was observed at, so
//! callers holding a stale id are rejected instead of silently mutating
//! state that now belongs to a different page.

use std::fmt;

/// A slot identified together with the generation it was observed at.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct ScopedPageId {
    pub slot: u32,
    pub gen: u64,
}

/// Whether a page is backed by an on-disk segment.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum PageBackingState {
    Unbacked,
    Backed {
        seg_uid: u128,
        slot_idx: u32,
        page_crc32c: u32,
    },
}

/// Errors returned by [`PageMetaTable`] operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PageStateError {
    InvalidSlot {
        slot: u32,
        num_slots: usize,
    },
    StaleGeneration {
        slot: u32,
        expected: u64,
        found: u64,
    },
    PartialPageCannotBeBacked {
        valid_tokens: u16,
        page_tokens: u16,
    },
    ZeroSegUid,
    InvalidPageTokens,
}

impl fmt::Display for PageStateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PageStateError::InvalidSlot { slot, num_slots } => {
                write!(f, "invalid slot {slot} for table with {num_slots} slots")
            }
            PageStateError::StaleGeneration {
                slot,
                expected,
                found,
            } => {
                write!(
                    f,
                    "stale generation for slot {slot}: expected {expected}, found {found}"
                )
            }
            PageStateError::PartialPageCannotBeBacked {
                valid_tokens,
                page_tokens,
            } => {
                write!(
                    f,
                    "partial page cannot be backed: {valid_tokens} valid tokens of {page_tokens}"
                )
            }
            PageStateError::ZeroSegUid => write!(f, "segment uid must not be zero"),
            PageStateError::InvalidPageTokens => write!(f, "page_tokens must be greater than zero"),
        }
    }
}

impl std::error::Error for PageStateError {}

#[derive(Debug, Clone)]
struct PageEntry {
    gen: u64,
    backing: PageBackingState,
}

/// Per-slot generation and backing state.
#[derive(Debug, Clone)]
pub struct PageMetaTable {
    entries: Vec<PageEntry>,
}

impl PageMetaTable {
    /// Creates a table with `num_slots` entries, each initialized to `gen = 1` and `Unbacked`.
    pub fn new(num_slots: usize) -> Self {
        Self {
            entries: vec![
                PageEntry {
                    gen: 1,
                    backing: PageBackingState::Unbacked,
                };
                num_slots
            ],
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    fn entry(&self, slot: u32) -> Result<&PageEntry, PageStateError> {
        self.entries
            .get(slot as usize)
            .ok_or(PageStateError::InvalidSlot {
                slot,
                num_slots: self.entries.len(),
            })
    }

    fn entry_mut(&mut self, slot: u32) -> Result<&mut PageEntry, PageStateError> {
        let num_slots = self.entries.len();
        self.entries
            .get_mut(slot as usize)
            .ok_or(PageStateError::InvalidSlot { slot, num_slots })
    }

    fn check_generation(&self, id: ScopedPageId) -> Result<(), PageStateError> {
        let entry = self.entry(id.slot)?;
        if entry.gen != id.gen {
            return Err(PageStateError::StaleGeneration {
                slot: id.slot,
                expected: entry.gen,
                found: id.gen,
            });
        }
        Ok(())
    }

    /// Returns the current `ScopedPageId { slot, gen }` for `slot`.
    pub fn current_id(&self, slot: u32) -> Result<ScopedPageId, PageStateError> {
        let entry = self.entry(slot)?;
        Ok(ScopedPageId {
            slot,
            gen: entry.gen,
        })
    }

    /// Increments `slot`'s generation by 1, resets its state to `Unbacked`, and returns the new `ScopedPageId`.
    pub fn bump_slot(&mut self, slot: u32) -> Result<ScopedPageId, PageStateError> {
        let entry = self.entry_mut(slot)?;
        entry.gen = entry.gen.wrapping_add(1).max(1);
        entry.backing = PageBackingState::Unbacked;
        Ok(ScopedPageId {
            slot,
            gen: entry.gen,
        })
    }

    /// Returns the backing state of `id` after checking slot bounds and exact generation match.
    pub fn backing(&self, id: ScopedPageId) -> Result<PageBackingState, PageStateError> {
        self.check_generation(id)?;
        Ok(self.entry(id.slot)?.backing)
    }

    /// Marks `id` as `Backed`.
    ///
    /// Checks in order: slot bounds, exact generation match,
    /// `page_tokens > 0`, `valid_tokens == page_tokens`, `seg_uid != 0`.
    pub fn mark_backed(
        &mut self,
        id: ScopedPageId,
        valid_tokens: u16,
        page_tokens: u16,
        seg_uid: u128,
        slot_idx: u32,
        page_crc32c: u32,
    ) -> Result<(), PageStateError> {
        self.check_generation(id)?;
        if page_tokens == 0 {
            return Err(PageStateError::InvalidPageTokens);
        }
        if valid_tokens != page_tokens {
            return Err(PageStateError::PartialPageCannotBeBacked {
                valid_tokens,
                page_tokens,
            });
        }
        if seg_uid == 0 {
            return Err(PageStateError::ZeroSegUid);
        }
        self.entry_mut(id.slot)?.backing = PageBackingState::Backed {
            seg_uid,
            slot_idx,
            page_crc32c,
        };
        Ok(())
    }

    /// Resets `id` back to `Unbacked` after checking slot bounds and exact generation match.
    pub fn mark_unbacked(&mut self, id: ScopedPageId) -> Result<(), PageStateError> {
        self.check_generation(id)?;
        self.entry_mut(id.slot)?.backing = PageBackingState::Unbacked;
        Ok(())
    }

    /// Resets all `Backed` slots referencing `seg_uid` back to `Unbacked`, returning how many were cleared.
    /// Leaves every slot's generation unchanged.
    pub fn invalidate_segment(&mut self, seg_uid: u128) -> usize {
        let mut cleared = 0;
        for entry in &mut self.entries {
            if let PageBackingState::Backed {
                seg_uid: backed_uid,
                ..
            } = entry.backing
            {
                if backed_uid == seg_uid {
                    entry.backing = PageBackingState::Unbacked;
                    cleared += 1;
                }
            }
        }
        cleared
    }

    /// Bumps every slot's generation and resets every slot to `Unbacked`.
    pub fn reset_all(&mut self) {
        for entry in &mut self.entries {
            entry.gen = entry.gen.wrapping_add(1).max(1);
            entry.backing = PageBackingState::Unbacked;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn backed(seg_uid: u128, slot_idx: u32, page_crc32c: u32) -> PageBackingState {
        PageBackingState::Backed {
            seg_uid,
            slot_idx,
            page_crc32c,
        }
    }

    #[test]
    fn empty_table() {
        let table = PageMetaTable::new(0);
        assert_eq!(table.len(), 0);
        assert!(table.is_empty());
        assert_eq!(
            table.current_id(0),
            Err(PageStateError::InvalidSlot {
                slot: 0,
                num_slots: 0
            })
        );
    }

    #[test]
    fn initial_state() {
        let table = PageMetaTable::new(4);
        assert_eq!(table.len(), 4);
        assert!(!table.is_empty());
        for slot in 0..4u32 {
            assert_eq!(table.current_id(slot), Ok(ScopedPageId { slot, gen: 1 }));
            assert_eq!(
                table.backing(ScopedPageId { slot, gen: 1 }),
                Ok(PageBackingState::Unbacked)
            );
        }
    }

    #[test]
    fn bounds_checks() {
        let mut table = PageMetaTable::new(2);
        let expected = PageStateError::InvalidSlot {
            slot: 2,
            num_slots: 2,
        };
        let bad = ScopedPageId { slot: 2, gen: 1 };
        assert_eq!(table.current_id(2), Err(expected.clone()));
        assert_eq!(table.bump_slot(2), Err(expected.clone()));
        assert_eq!(table.backing(bad), Err(expected.clone()));
        assert_eq!(
            table.mark_backed(bad, 16, 16, 1, 0, 0),
            Err(expected.clone())
        );
        assert_eq!(table.mark_unbacked(bad), Err(expected));
        // Far out of bounds too.
        assert_eq!(
            table.current_id(u32::MAX),
            Err(PageStateError::InvalidSlot {
                slot: u32::MAX,
                num_slots: 2
            })
        );
    }

    #[test]
    fn bump_slot_increments_and_resets() {
        let mut table = PageMetaTable::new(2);
        let id = table.current_id(0).unwrap();
        table.mark_backed(id, 16, 16, 42, 3, 0xdead_beef).unwrap();
        assert_eq!(table.backing(id), Ok(backed(42, 3, 0xdead_beef)));

        let new_id = table.bump_slot(0).unwrap();
        assert_eq!(new_id, ScopedPageId { slot: 0, gen: 2 });
        assert_eq!(table.current_id(0), Ok(new_id));
        assert_eq!(table.backing(new_id), Ok(PageBackingState::Unbacked));
        // Other slot untouched.
        assert_eq!(table.current_id(1), Ok(ScopedPageId { slot: 1, gen: 1 }));
    }

    #[test]
    fn stale_generation_rejected() {
        let mut table = PageMetaTable::new(1);
        let old = table.current_id(0).unwrap();
        table.bump_slot(0).unwrap();
        let stale = PageStateError::StaleGeneration {
            slot: 0,
            expected: 2,
            found: 1,
        };
        assert_eq!(table.backing(old), Err(stale.clone()));
        assert_eq!(table.mark_backed(old, 16, 16, 1, 0, 0), Err(stale.clone()));
        assert_eq!(table.mark_unbacked(old), Err(stale));
    }

    #[test]
    fn mark_backed_validation() {
        let mut table = PageMetaTable::new(1);
        let id = table.current_id(0).unwrap();

        assert_eq!(
            table.mark_backed(id, 0, 0, 1, 0, 0),
            Err(PageStateError::InvalidPageTokens)
        );
        assert_eq!(
            table.mark_backed(id, 0, 16, 1, 0, 0),
            Err(PageStateError::PartialPageCannotBeBacked {
                valid_tokens: 0,
                page_tokens: 16
            })
        );
        assert_eq!(
            table.mark_backed(id, 8, 16, 1, 0, 0),
            Err(PageStateError::PartialPageCannotBeBacked {
                valid_tokens: 8,
                page_tokens: 16
            })
        );
        assert_eq!(
            table.mark_backed(id, 17, 16, 1, 0, 0),
            Err(PageStateError::PartialPageCannotBeBacked {
                valid_tokens: 17,
                page_tokens: 16
            })
        );
        assert_eq!(
            table.mark_backed(id, 16, 16, 0, 0, 0),
            Err(PageStateError::ZeroSegUid)
        );
        // All failures leave state untouched.
        assert_eq!(table.backing(id), Ok(PageBackingState::Unbacked));
    }

    #[test]
    fn mark_backed_validation_order() {
        let mut table = PageMetaTable::new(1);
        let id = table.current_id(0).unwrap();
        // page_tokens == 0 wins over partial and zero seg_uid.
        assert_eq!(
            table.mark_backed(id, 0, 0, 0, 0, 0),
            Err(PageStateError::InvalidPageTokens)
        );
        // Partial wins over zero seg_uid.
        assert_eq!(
            table.mark_backed(id, 1, 16, 0, 0, 0),
            Err(PageStateError::PartialPageCannotBeBacked {
                valid_tokens: 1,
                page_tokens: 16
            })
        );
        // Stale generation wins over all value checks.
        table.bump_slot(0).unwrap();
        assert_eq!(
            table.mark_backed(id, 0, 0, 0, 0, 0),
            Err(PageStateError::StaleGeneration {
                slot: 0,
                expected: 2,
                found: 1
            })
        );
    }

    #[test]
    fn failed_mark_backed_preserves_previous_backing() {
        let mut table = PageMetaTable::new(1);
        let id = table.current_id(0).unwrap();
        table.mark_backed(id, 16, 16, 7, 2, 99).unwrap();
        assert!(table.mark_backed(id, 8, 16, 8, 0, 0).is_err());
        assert!(table.mark_backed(id, 16, 16, 0, 0, 0).is_err());
        assert!(table.mark_backed(id, 0, 0, 8, 0, 0).is_err());
        assert_eq!(table.backing(id), Ok(backed(7, 2, 99)));
    }

    #[test]
    fn mark_backed_then_unbacked() {
        let mut table = PageMetaTable::new(2);
        let id = table.current_id(1).unwrap();
        table
            .mark_backed(id, 32, 32, 0x1234_5678_9abc_def0, 5, 0xcafebabe)
            .unwrap();
        assert_eq!(
            table.backing(id),
            Ok(backed(0x1234_5678_9abc_def0, 5, 0xcafebabe))
        );
        table.mark_unbacked(id).unwrap();
        assert_eq!(table.backing(id), Ok(PageBackingState::Unbacked));
        // Idempotent: unbacking an unbacked page is fine.
        table.mark_unbacked(id).unwrap();
        assert_eq!(table.backing(id), Ok(PageBackingState::Unbacked));
    }

    #[test]
    fn invalidate_segment_clears_only_matching() {
        let mut table = PageMetaTable::new(4);
        let ids: Vec<ScopedPageId> = (0..4).map(|s| table.current_id(s).unwrap()).collect();
        table.mark_backed(ids[0], 16, 16, 100, 0, 1).unwrap();
        table.mark_backed(ids[1], 16, 16, 200, 1, 2).unwrap();
        table.mark_backed(ids[2], 16, 16, 100, 2, 3).unwrap();
        // ids[3] stays Unbacked.

        assert_eq!(table.invalidate_segment(100), 2);
        assert_eq!(table.backing(ids[0]), Ok(PageBackingState::Unbacked));
        assert_eq!(table.backing(ids[1]), Ok(backed(200, 1, 2)));
        assert_eq!(table.backing(ids[2]), Ok(PageBackingState::Unbacked));
        assert_eq!(table.backing(ids[3]), Ok(PageBackingState::Unbacked));
        // Generations unchanged.
        for (slot, id) in ids.iter().enumerate() {
            assert_eq!(table.current_id(slot as u32), Ok(*id));
        }
        // Second call and unknown segment clear nothing.
        assert_eq!(table.invalidate_segment(100), 0);
        assert_eq!(table.invalidate_segment(999), 0);
        assert_eq!(table.invalidate_segment(0), 0);
    }

    #[test]
    fn reset_all_bumps_and_clears() {
        let mut table = PageMetaTable::new(3);
        let ids: Vec<ScopedPageId> = (0..3).map(|s| table.current_id(s).unwrap()).collect();
        table.mark_backed(ids[0], 16, 16, 1, 0, 1).unwrap();
        table.mark_backed(ids[2], 16, 16, 2, 2, 3).unwrap();
        // Bump one slot first so generations differ.
        table.bump_slot(1).unwrap();

        table.reset_all();

        for slot in 0..3u32 {
            let expected_gen = if slot == 1 { 3 } else { 2 };
            let id = table.current_id(slot).unwrap();
            assert_eq!(
                id,
                ScopedPageId {
                    slot,
                    gen: expected_gen
                }
            );
            assert_eq!(table.backing(id), Ok(PageBackingState::Unbacked));
        }
        // Every prior id is stale now.
        for id in ids {
            assert!(matches!(
                table.backing(id),
                Err(PageStateError::StaleGeneration { .. })
            ));
            assert!(matches!(
                table.mark_unbacked(id),
                Err(PageStateError::StaleGeneration { .. })
            ));
        }
        assert!(matches!(
            table.backing(ScopedPageId { slot: 1, gen: 2 }),
            Err(PageStateError::StaleGeneration {
                expected: 3,
                found: 2,
                ..
            })
        ));
    }

    #[test]
    fn reset_all_on_empty_table() {
        let mut table = PageMetaTable::new(0);
        table.reset_all();
        assert!(table.is_empty());
        assert_eq!(table.invalidate_segment(1), 0);
    }

    #[test]
    fn error_display_and_trait() {
        let err = PageStateError::StaleGeneration {
            slot: 3,
            expected: 2,
            found: 1,
        };
        assert!(err.to_string().contains("3"));
        let _: &dyn std::error::Error = &err;
        assert_eq!(err.clone(), err);
    }
}

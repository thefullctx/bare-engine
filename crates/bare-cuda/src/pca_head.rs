//! Stream-only randomized PCA and mapped draft shortlist. All addresses are device pointers.
use crate::{CudaError, CudaModule, CudaStream};
use std::ffi::c_void;

pub const RANK: usize = 256;
pub const SHORTLIST: usize = 2048;
pub const MAX_SHORTLIST: usize = 4096;
pub const HASH_BYTES: usize = 65536 * 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    vocab: usize,
    dim: usize,
    rank: usize,
    k: usize,
}
impl Shape {
    pub fn new(vocab: usize, dim: usize, rank: usize, k: usize) -> Result<Self, String> {
        if rank == 0
            || !rank.is_multiple_of(16)
            || rank > dim.min(vocab)
            || k == 0
            || k > MAX_SHORTLIST.min(vocab)
            || !dim.is_multiple_of(8)
            || vocab.saturating_mul(dim) > i32::MAX as usize
            || vocab.max(dim).saturating_mul(rank + 16) > i32::MAX as usize
            || vocab.max(dim).div_ceil(16) > 65535
        {
            return Err(format!(
                "invalid PCA shape {vocab}x{dim}, rank {rank}, k {k}"
            ));
        }
        Ok(Self {
            vocab,
            dim,
            rank,
            k,
        })
    }
    pub fn vocab(self) -> usize {
        self.vocab
    }
    pub fn dim(self) -> usize {
        self.dim
    }
    pub fn rank(self) -> usize {
        self.rank
    }
    pub fn k(self) -> usize {
        self.k
    }
    pub fn width(self) -> usize {
        (self.rank + 16).min(self.dim).min(self.vocab)
    }
    pub fn build_bytes(self) -> usize {
        4 * self.width() * (self.dim + self.vocab + 2)
    }
    pub fn payload_bytes(self) -> usize {
        self.dim * self.rank * 2 + self.vocab * (self.rank + 4)
    }
    pub fn bytes(self) -> usize {
        self.payload_bytes()
            + 4 * (self.rank + self.vocab + self.k + 3 + self.vocab.div_ceil(4096) * 256)
    }
    /// Contiguous layout: BF16 V, E4M3 U, scales, projection, scores, ids, radix scratch.
    pub fn layout(self, base: u64) -> Buffers {
        let u = base + (self.dim * self.rank * 2) as u64;
        let scales = u + (self.vocab * self.rank) as u64;
        let projection = scales + 4 * self.vocab as u64;
        let scores = projection + 4 * self.rank as u64;
        let ids = scores + 4 * self.vocab as u64;
        Buffers {
            shape: self,
            v: base,
            u,
            scales,
            projection,
            scores,
            ids,
            state: ids + 4 * self.k as u64,
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Buffers {
    pub shape: Shape,
    v: u64,
    u: u64,
    scales: u64,
    pub projection: u64,
    pub scores: u64,
    pub ids: u64,
    state: u64,
}

// Resolve all handles before graph capture. The module owns them for its lifetime.
macro_rules! kernels {
    ($($name:ident),+) => {
        pub struct PcaKernels {
            _module: CudaModule,
            $($name: *mut c_void),+
        }

        impl PcaKernels {
            pub fn load() -> Result<Self, CudaError> {
                let cubin = include_bytes!(concat!(env!("OUT_DIR"), "/pca_head.cubin"));
                let module = CudaModule::from_cubin(cubin)?;
                Ok(Self {
                    $($name: module.function(concat!("pca_", stringify!($name)))?.raw()),+,
                    _module: module,
                })
            }
        }
    }
}
kernels!(
    hash, sketch, mul, qr, round, energy, basis, pack, project, score, hist, select, gather, sort
);
// SAFETY: immutable handles to context-owned functions, no shared launch state.
unsafe impl Send for PcaKernels {}
unsafe impl Sync for PcaKernels {}

macro_rules! launch {
    ($this:ident, $st:ident, $name:ident, $x:expr, $y:expr, $($arg:expr),+) => {{
        // The driver copies either a u64 address or the low i32 of a little-endian slot.
        let mut args = [$(($arg) as u64),+];
        let mut pointers = args.each_mut().map(|x| std::ptr::from_mut(x).cast());
        // SAFETY: the module owns the function and the slots mirror its parameter order.
        let code = unsafe {
            crate::ffi::cuLaunchKernel(
                $this.$name, $x as u32, $y as u32, 1, 256, 1, 1, 0,
                $st.raw(), pointers.as_mut_ptr(), std::ptr::null_mut(),
            )
        };
        crate::check(code, concat!("cuLaunchKernel(pca_", stringify!($name), ")"))?;
    }}
}
impl PcaKernels {
    /// Hash workspace is HASH_BYTES. The input is [vocab,dim] BF16.
    pub fn fingerprint(
        &self,
        st: &CudaStream,
        w: u64,
        s: Shape,
        out: u64,
    ) -> Result<(), CudaError> {
        launch!(self, st, hash, 256, 1, w, out, s.vocab * s.dim);
        Ok(())
    }
    /// tmp has Shape::build_bytes() bytes and may be released after stream completion.
    pub fn build(&self, st: &CudaStream, w: u64, b: Buffers, tmp: u64) -> Result<(), CudaError> {
        let Shape {
            vocab: n,
            dim: d,
            rank: r,
            ..
        } = b.shape;
        let l = b.shape.width();
        let q = tmp;
        let y = q + (4 * d * l) as u64;
        launch!(self, st, sketch, (d * l).div_ceil(256), 1, q, d * l);
        for _ in 0..3 {
            launch!(
                self,
                st,
                mul,
                l.div_ceil(16),
                n.div_ceil(16),
                w,
                q,
                y,
                n,
                d,
                l,
                0
            );
            launch!(
                self,
                st,
                mul,
                l.div_ceil(16),
                d.div_ceil(16),
                w,
                y,
                q,
                d,
                n,
                l,
                1
            );
            for j in 0..l {
                launch!(self, st, qr, 1, 1, q, d, l, j, 1);
                if j + 1 < l {
                    launch!(self, st, qr, l - 1 - j, 1, q, d, l, j, 0);
                }
            }
        }
        launch!(self, st, round, (d * l).div_ceil(256), 1, q, d * l);
        launch!(
            self,
            st,
            mul,
            l.div_ceil(16),
            n.div_ceil(16),
            w,
            q,
            y,
            n,
            d,
            l,
            0
        );
        let energy = y + (4 * n * l) as u64;
        let order = energy + (4 * l) as u64;
        launch!(self, st, energy, l, 1, y, energy, n, l);
        launch!(self, st, basis, l, 1, q, b.v, energy, order, d, l, r);
        launch!(self, st, pack, n, 1, y, b.u, b.scales, order, l, r);
        Ok(())
    }
    /// BF16 hidden state to distinct token ids, best first. No allocation or synchronization.
    pub fn shortlist(
        &self,
        st: &CudaStream,
        h: u64,
        b: Buffers,
    ) -> Result<(u64, usize), CudaError> {
        self.select_ids(st, h, b, b.scores)
    }

    /// The same set in ascending token order for mapped argmax tie breaking.
    pub fn mapped_shortlist(
        &self,
        st: &CudaStream,
        h: u64,
        b: Buffers,
    ) -> Result<(u64, usize), CudaError> {
        self.select_ids(st, h, b, 0)
    }

    fn select_ids(
        &self,
        st: &CudaStream,
        h: u64,
        b: Buffers,
        sort_scores: u64,
    ) -> Result<(u64, usize), CudaError> {
        let Shape {
            vocab: n,
            dim: d,
            rank: r,
            k,
        } = b.shape;
        launch!(self, st, project, r, 1, b.v, h, b.projection, d);
        launch!(
            self,
            st,
            score,
            n.div_ceil(16),
            1,
            b.u,
            b.scales,
            b.projection,
            b.scores,
            n,
            r
        );
        let tiles = n.div_ceil(4096);
        for shift in [24, 16, 8, 0] {
            launch!(self, st, hist, tiles, 1, b.scores, b.state, n, shift);
            launch!(self, st, select, 1, 1, b.state, tiles, shift, k);
        }
        launch!(self, st, gather, tiles, 1, b.scores, b.state, b.ids, n, k);
        launch!(self, st, sort, 1, 1, sort_scores, b.ids, k);
        Ok((b.ids, k))
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pca_head_layout_and_limits() {
        let s = Shape::new(262144, 3072, RANK, SHORTLIST).unwrap();
        let b = s.layout(0);
        assert_eq!(b.projection, s.payload_bytes() as u64);
        assert_eq!(b.state as usize + 12 + 64 * 1024, s.bytes());
        assert!(s.bytes() < 68 * 1024 * 1024);
        for (r, k) in [(0, 1), (17, 1), (256, 0), (256, 4097)] {
            assert!(Shape::new(8192, 3072, r, k).is_err());
        }
        assert!(Shape::new(256, 256, 256, 257).is_err());
    }
}

//! Cross-model draft head. Only the draft distribution is approximated.
//! The caller retains the original BF16 weight for exact shortlist rescoring.
use crate::prefix_cache::ssd_cache::crc::{crc32c, crc32c_append};
use bare_cuda::pca_head::{Buffers, PcaKernels, HASH_BYTES};
pub use bare_cuda::pca_head::{Shape, RANK, SHORTLIST};
use bare_cuda::{copy_from_device_on_stream, copy_to_device_sync, CudaStream, DeviceBuffer};
use sha2::{Digest, Sha256};
use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

const VERSION: u32 = 1;
const HEADER: usize = 56;
type Fingerprint = [u8; 32];

fn header(shape: Shape, fp: Fingerprint) -> [u8; HEADER] {
    let mut h = [0; HEADER];
    h[..8].copy_from_slice(b"BAREPCA1");
    for (dst, num) in h[8..24].as_chunks_mut::<4>().0.iter_mut().zip([
        VERSION,
        shape.vocab() as u32,
        shape.dim() as u32,
        shape.rank() as u32,
    ]) {
        dst.copy_from_slice(&num.to_le_bytes());
    }
    h[24..].copy_from_slice(&fp);
    h
}
fn cache_path(dir: &Path, fp: Fingerprint, rank: usize) -> PathBuf {
    let hex: String = fp.iter().map(|b| format!("{b:02x}")).collect();
    dir.join(format!("{hex}_r{rank}.bpca"))
}
fn cache_dir() -> Option<PathBuf> {
    std::env::var_os("BARE_PCA_CACHE_DIR")
        .filter(|p| !p.is_empty())
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache/bare/pca")))
}

// All lengths are derived from the caller's validated shape, never from disk.
fn read_cache(path: &Path, s: Shape, fp: Fingerprint) -> io::Result<Vec<u8>> {
    let mut f = File::open(path)?;
    let mut h = [0; HEADER];
    let mut crc = [0; 4];
    f.read_exact(&mut h)?;
    f.read_exact(&mut crc)?;
    if h != header(s, fp) || f.metadata()?.len() != (HEADER + 4 + s.payload_bytes()) as u64 {
        return Err(io::ErrorKind::InvalidData.into());
    }
    let mut data = vec![0; s.payload_bytes()];
    f.read_exact(&mut data)?;
    if crc32c_append(crc32c(&h), &data) != u32::from_le_bytes(crc) {
        return Err(io::ErrorKind::InvalidData.into());
    }
    Ok(data)
}
fn write_cache(path: &Path, s: Shape, fp: Fingerprint, data: &[u8]) -> io::Result<()> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let h = header(s, fp);
    let crc = crc32c_append(crc32c(&h), data);
    fs::create_dir_all(path.parent().unwrap())?;
    let tmp = path.with_extension(format!(
        "{}.{}.tmp",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    let mut f = File::create_new(&tmp)?;
    let result = (|| {
        f.write_all(&h)?;
        f.write_all(&crc.to_le_bytes())?;
        f.write_all(data)?;
        f.sync_all()?;
        fs::rename(&tmp, path)
    })();
    if result.is_err() {
        let _ = fs::remove_file(tmp);
    }
    result
}

pub struct PcaDraftHead {
    storage: DeviceBuffer,
    shape: Shape,
}
impl PcaDraftHead {
    pub fn shape(&self) -> Shape {
        self.shape
    }
    pub fn buffers(&self) -> Buffers {
        self.shape.layout(self.storage.as_device_ptr())
    }
    pub fn bytes(&self) -> usize {
        self.storage.len_bytes()
    }

    /// Graph-safe two-stage head. The same BF16 matrix used for construction
    /// must remain live for rescoring. Output is k FP32 logits in token order.
    pub fn score(
        kernels: &PcaKernels,
        exact: &bare_cuda::nemochonk_kernels::NemoChonkKernels,
        st: &CudaStream,
        b: Buffers,
        h: u64,
        w: u64,
        logits: u64,
    ) -> Result<(u64, usize), bare_cuda::CudaError> {
        let (ids, k) = kernels.mapped_shortlist(st, h, b)?;
        exact.lm_head_shortlist(st, h, w, ids, logits, k, b.shape.dim())?;
        Ok((ids, k))
    }

    /// Load or build from a device BF16 [vocab,dim] matrix. Only initialization
    /// synchronizes. The cache is optional, including on read-only deployments.
    pub fn build(
        kernels: &PcaKernels,
        st: &CudaStream,
        w: u64,
        shape: Shape,
    ) -> Result<Self, String> {
        Self::build_guarded(kernels, st, w, shape, |_| Ok(()))
    }
    pub(crate) fn build_guarded(
        kernels: &PcaKernels,
        st: &CudaStream,
        w: u64,
        shape: Shape,
        guard: impl Fn(usize) -> Result<(), String>,
    ) -> Result<Self, String> {
        guard(shape.bytes() + HASH_BYTES * 2 + shape.payload_bytes())?;
        let cuda = |e: bare_cuda::CudaError| e.to_string();
        let storage = DeviceBuffer::alloc(shape.bytes()).map_err(cuda)?;
        let head = Self { storage, shape };
        let base = head.storage.as_device_ptr();
        let cache = if let Some(dir) = cache_dir() {
            let hash = DeviceBuffer::alloc(HASH_BYTES).map_err(cuda)?;
            kernels
                .fingerprint(st, w, shape, hash.as_device_ptr())
                .map_err(cuda)?;
            let mut hashes = vec![0; HASH_BYTES];
            copy_from_device_on_stream(&mut hashes, hash.as_device_ptr(), st).map_err(cuda)?;
            let fp: Fingerprint = Sha256::digest(hashes).into();
            let path = cache_path(&dir, fp, shape.rank());
            if let Ok(data) = read_cache(&path, shape, fp) {
                copy_to_device_sync(base, &data).map_err(cuda)?;
                return Ok(head);
            }
            Some((path, fp))
        } else {
            None
        };
        guard(shape.build_bytes())?;
        let tmp = DeviceBuffer::alloc(shape.build_bytes()).map_err(cuda)?;
        kernels
            .build(st, w, head.buffers(), tmp.as_device_ptr())
            .map_err(cuda)?;
        st.synchronize().map_err(cuda)?;
        drop(tmp);
        if let Some((path, fp)) = cache {
            let mut data = vec![0; shape.payload_bytes()];
            copy_from_device_on_stream(&mut data, base, st).map_err(cuda)?;
            if let Err(e) = write_cache(&path, shape, fp, &data) {
                eprintln!("PCA cache {}: {e}", path.display());
            }
        }
        Ok(head)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nemochonk_ref::{bf16_round, e4m3fn_to_f32, f32_to_e4m3fn};

    #[test]
    fn atomic_cache_reload_and_corruption() {
        assert_eq!(crc32c(b"123456789"), 0xe3069283);
        let dir = std::env::temp_dir().join(format!(
            "bare-pca-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let s = Shape::new(73, 32, 16, 8).unwrap();
        let fp = [0xab; 32];
        let path = cache_path(&dir, fp, 16);
        assert!(path.ends_with(format!("{}_r16.bpca", "ab".repeat(32))));
        for value in [7, 11] {
            let data = vec![value; s.payload_bytes()];
            write_cache(&path, s, fp, &data).unwrap();
            assert_eq!(read_cache(&path, s, fp).unwrap(), data);
        }
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 1);
        let bytes = fs::read(&path).unwrap();
        assert_eq!(&bytes[..8], b"BAREPCA1");
        assert!(read_cache(&path, s, [0; 32]).is_err());
        for pos in [0, 8, 12, 16, 20, 24, HEADER, HEADER + 4, bytes.len() - 1] {
            let mut bad = bytes.clone();
            bad[pos] ^= 1;
            fs::write(&path, bad).unwrap();
            assert!(read_cache(&path, s, fp).is_err());
        }
        fs::write(&path, &bytes[..bytes.len() - 1]).unwrap();
        assert!(read_cache(&path, s, fp).is_err());
        fs::remove_dir_all(dir).unwrap();
    }

    fn mix(i: usize) -> u64 {
        let mut z = (i as u64 + 1).wrapping_mul(0x9e3779b97f4a7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }
    fn dot(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b).fold(0., |s, (x, y)| x.mul_add(*y, s))
    }
    fn block_dot(a: &[f32], b: &[f32]) -> f32 {
        let mut t = [0f32; 256];
        for (i, (x, y)) in a.iter().zip(b).enumerate() {
            t[i % 256] = x.mul_add(*y, t[i % 256]);
        }
        let mut n = 128;
        while n > 0 {
            for i in 0..n {
                t[i] += t[i + n];
            }
            n /= 2;
        }
        t[0]
    }

    struct CpuHead {
        v: Vec<Vec<f32>>,
        u: Vec<Vec<f32>>,
        scales: Vec<f32>,
    }
    impl CpuHead {
        // Same accumulation order as the tiled matrix products and MGS kernels.
        fn build(w: &[f32], s: Shape) -> Self {
            let (d, l, r) = (s.dim(), s.width(), s.rank());
            let mut q: Vec<Vec<f32>> = (0..l)
                .map(|j| {
                    (0..d)
                        .map(|i| if mix(i * l + j) >> 63 == 1 { 1. } else { -1. })
                        .collect()
                })
                .collect();
            for _ in 0..3 {
                for col in &mut q {
                    let mut z = vec![0.; d];
                    for row in w.chunks_exact(d) {
                        let y = dot(row, col);
                        for (v, x) in z.iter_mut().zip(row) {
                            *v = x.mul_add(y, *v);
                        }
                    }
                    *col = z;
                }
                for j in 0..l {
                    let (left, right) = q.split_at_mut(j + 1);
                    let pivot = &mut left[j];
                    let norm = block_dot(pivot, pivot).sqrt();
                    if norm > 0. {
                        for x in &mut *pivot {
                            *x /= norm;
                        }
                    }
                    for col in right {
                        let coeff = block_dot(pivot, col);
                        for (x, y) in col.iter_mut().zip(pivot.iter()) {
                            *x = (-coeff).mul_add(*y, *x);
                        }
                    }
                }
            }
            for x in q.iter_mut().flatten() {
                *x = bf16_round(*x);
            }
            let energy: Vec<_> = q
                .iter()
                .map(|col| {
                    let z: Vec<_> = w.chunks_exact(d).map(|row| dot(row, col)).collect();
                    block_dot(&z, &z)
                })
                .collect();
            let v: Vec<_> = top(&energy, r).into_iter().map(|i| q[i].clone()).collect();
            let mut scales = Vec::new();
            let u = w
                .chunks_exact(d)
                .map(|row| {
                    let vals: Vec<_> = v.iter().map(|col| dot(row, col)).collect();
                    let m = vals.iter().map(|x| x.abs()).fold(0., f32::max);
                    let scale = if m == 0. { 1. } else { m / 448. };
                    scales.push(scale);
                    vals.iter()
                        .map(|x| e4m3fn_to_f32(f32_to_e4m3fn((x / scale).clamp(-448., 448.))))
                        .collect()
                })
                .collect();
            Self { v, u, scales }
        }
        fn scores(&self, h: &[f32]) -> (Vec<f32>, Vec<f32>) {
            let p: Vec<_> = self.v.iter().map(|col| block_dot(col, h)).collect();
            let scores = self
                .u
                .iter()
                .zip(&self.scales)
                .map(|(row, scale)| {
                    let mut lanes = [0f32; 16];
                    for (i, (x, y)) in row.iter().zip(&p).enumerate() {
                        let lane = i / 16 % 16;
                        lanes[lane] = x.mul_add(*y, lanes[lane]);
                    }
                    for n in [8, 4, 2, 1] {
                        for i in 0..n {
                            lanes[i] += lanes[i + n];
                        }
                    }
                    lanes[0] * scale
                })
                .collect();
            (p, scores)
        }
    }
    fn top(scores: &[f32], k: usize) -> Vec<usize> {
        let mut ids: Vec<_> = (0..scores.len()).collect();
        ids.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
        ids.truncate(k);
        ids
    }
    fn random(i: usize) -> f32 {
        bf16_round((mix(i + 1000000) >> 40) as f32 / 8388608. - 1.)
    }
    fn matrix(s: Shape) -> Vec<f32> {
        // Twelve latent features mixed across all dimensions, with full-rank noise.
        (0..s.vocab() * s.dim())
            .map(|i| {
                let (row, col) = (i / s.dim(), i % s.dim());
                bf16_round(random(row * 12 + col % 12) + 0.01 * random(i + 300000))
            })
            .collect()
    }
    #[test]
    fn randomized_reconstruction_and_recall() {
        let s = Shape::new(512, 48, 16, 32).unwrap();
        let w = matrix(s);
        let cpu = CpuHead::build(&w, s);
        let mut error = 0.;
        for (i, row) in w.chunks_exact(s.dim()).enumerate() {
            let mut approx = vec![0.; s.dim()];
            for (col, u) in cpu.v.iter().zip(&cpu.u[i]) {
                for (a, x) in approx.iter_mut().zip(col) {
                    *a += x * u * cpu.scales[i];
                }
            }
            error += row
                .iter()
                .zip(approx)
                .map(|(x, y)| (x - y).powi(2))
                .sum::<f32>();
        }
        let relative = (error / dot(&w, &w)).sqrt();
        assert!(relative < 0.06, "relative error {relative}");
        let mut hits = 0;
        for i in 0..32 {
            let h: Vec<_> = (0..s.dim())
                .map(|j| random(700000 + i * s.dim() + j))
                .collect();
            let exact: Vec<_> = w.chunks_exact(s.dim()).map(|row| dot(row, &h)).collect();
            let ids = top(&cpu.scores(&h).1, s.k());
            let want = top(&exact, 16);
            assert!(ids.contains(&want[0]));
            hits += want.iter().filter(|id| ids.contains(id)).count();
        }
        assert!(hits >= 500, "{hits}/512");
    }

    #[test]
    #[ignore = "requires GB10"]
    fn pca_draft_head_gpu_matches_cpu_and_top1_recall() {
        use bare_cuda::{CudaContext, CudaDevice};
        bare_cuda::init().unwrap();
        let ctx = CudaContext::primary(&CudaDevice::get(0).unwrap()).unwrap();
        ctx.set_current().unwrap();
        let st = CudaStream::new().unwrap();
        let kernels = PcaKernels::load().unwrap();
        let exact_kernels = bare_cuda::nemochonk_kernels::NemoChonkKernels::load().unwrap();
        let s = Shape::new(8201, 48, 16, 127).unwrap();
        let w = matrix(s);
        let cpu = CpuHead::build(&w, s);
        let upload = |values: &[f32]| {
            let bytes: Vec<_> = values
                .iter()
                .flat_map(|x| ((x.to_bits() >> 16) as u16).to_le_bytes())
                .collect();
            let buf = DeviceBuffer::alloc(bytes.len()).unwrap();
            copy_to_device_sync(buf.as_device_ptr(), &bytes).unwrap();
            buf
        };
        let weight = upload(&w);
        let logits = DeviceBuffer::alloc(4 * s.k()).unwrap();
        let storage = DeviceBuffer::alloc(s.bytes()).unwrap();
        let tmp = DeviceBuffer::alloc(s.build_bytes()).unwrap();
        let b = s.layout(storage.as_device_ptr());
        kernels
            .build(&st, weight.as_device_ptr(), b, tmp.as_device_ptr())
            .unwrap();
        let read = |ptr, n| {
            let mut bytes = vec![0; 4 * n];
            copy_from_device_on_stream(&mut bytes, ptr, &st).unwrap();
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|x| u32::from_le_bytes(*x))
                .collect::<Vec<_>>()
        };
        let mut hits = 0;
        for i in 0..=16 {
            let h: Vec<_> = (0..s.dim())
                .map(|j| {
                    if i == 0 {
                        0.
                    } else {
                        random(700000 + i * s.dim() + j)
                    }
                })
                .collect();
            let hidden = upload(&h);
            let (ids, k) = kernels.shortlist(&st, hidden.as_device_ptr(), b).unwrap();
            let got: Vec<_> = read(ids, k).into_iter().map(|x| x as usize).collect();
            let (p, scores) = cpu.scores(&h);
            for (x, y) in read(b.projection, s.rank()).into_iter().zip(p) {
                assert!((f32::from_bits(x) - y).abs() < 1e-5);
            }
            assert_eq!(got, top(&scores, k));
            let (mapped, k) = PcaDraftHead::score(
                &kernels,
                &exact_kernels,
                &st,
                b,
                hidden.as_device_ptr(),
                weight.as_device_ptr(),
                logits.as_device_ptr(),
            )
            .unwrap();
            let mut sorted = got.clone();
            sorted.sort_unstable();
            let mapped = read(mapped, k);
            let actual = read(logits.as_device_ptr(), k);
            for ((id, index), bits) in mapped.into_iter().zip(sorted).zip(actual) {
                assert_eq!(id as usize, index);
                let row = &w[index * s.dim()..][..s.dim()];
                let mut lanes = [0f32; 32];
                for (j, (x, y)) in row.iter().zip(&h).enumerate() {
                    let lane = j / 8 % 32;
                    lanes[lane] = x.mul_add(*y, lanes[lane]);
                }
                for n in [16, 8, 4, 2, 1] {
                    for j in 0..n {
                        lanes[j] += lanes[j + n];
                    }
                }
                assert_eq!(bits, lanes[0].to_bits());
            }
            if i == 0 {
                continue;
            }
            let exact: Vec<_> = w.chunks_exact(s.dim()).map(|row| dot(row, &h)).collect();
            let want = top(&exact, 16);
            assert!(got.contains(&want[0]));
            hits += want.iter().filter(|id| got.contains(id)).count();
        }
        assert!(hits >= 250, "{hits}/256");

        // Exercise all 16 vector lanes and replay the default shape with a
        // different hidden state. The all-tied pass must choose ids 0..2048.
        let s = Shape::new(8201, 288, RANK, SHORTLIST).unwrap();
        let w = matrix(s);
        let weight = upload(&w);
        let hidden = upload(&vec![0.; s.dim()]);
        let logits = DeviceBuffer::alloc(4 * s.k()).unwrap();
        let storage = DeviceBuffer::alloc(s.bytes()).unwrap();
        let tmp = DeviceBuffer::alloc(s.build_bytes()).unwrap();
        let b = s.layout(storage.as_device_ptr());
        kernels
            .build(&st, weight.as_device_ptr(), b, tmp.as_device_ptr())
            .unwrap();
        st.synchronize().unwrap();
        let graph = bare_cuda::CudaGraphExec::capture(&st, || {
            PcaDraftHead::score(
                &kernels,
                &exact_kernels,
                &st,
                b,
                hidden.as_device_ptr(),
                weight.as_device_ptr(),
                logits.as_device_ptr(),
            )
            .map(|_| ())
        })
        .unwrap();
        graph.launch(&st).unwrap();
        assert_eq!(read(b.ids, s.k()), (0..s.k() as u32).collect::<Vec<_>>());
        let h: Vec<_> = (0..s.dim()).map(|j| random(700000 + j)).collect();
        let bytes: Vec<_> = h
            .iter()
            .flat_map(|x| ((x.to_bits() >> 16) as u16).to_le_bytes())
            .collect();
        copy_to_device_sync(hidden.as_device_ptr(), &bytes).unwrap();
        graph.launch(&st).unwrap();
        let scores: Vec<_> = read(b.scores, s.vocab())
            .into_iter()
            .map(f32::from_bits)
            .collect();
        let mut expected = top(&scores, s.k());
        expected.sort_unstable();
        let got: Vec<_> = read(b.ids, s.k()).into_iter().map(|x| x as usize).collect();
        assert_eq!(got, expected);
        let exact: Vec<_> = w.chunks_exact(s.dim()).map(|row| dot(row, &h)).collect();
        assert!(top(&exact, 16).iter().all(|id| got.contains(id)));
    }
}

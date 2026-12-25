use std::sync::{Mutex, MutexGuard};

use bare_cuda::muse_glimmer_kernels::{
    Attention, Begin, GateUp, KvFormat, MuseGlimmerKernels, NormOut, Ring, Segments, Step,
    STEP_ROWS,
};
use bare_cuda::{
    copy_from_device_sync, copy_to_device_sync, CudaContext, CudaDevice, CudaStream, DeviceBuffer,
};

// Tests share one primary CUDA context. Graph capture in one test conflicts with
// concurrent legacy-stream copies from another thread on blocking streams (the driver
// can fail with CUDA_ERROR_STREAM_CAPTURE_IMPLICIT or crash inside cuMemcpyDtoH_v2), so
// serialize GPU tests as in the other CUDA test modules.
static GPU: Mutex<()> = Mutex::new(());

fn context() -> (MutexGuard<'static, ()>, CudaContext) {
    let guard = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let ctx = CudaContext::primary(&CudaDevice::get(0).unwrap()).unwrap();
    (guard, ctx)
}

fn buffer(values: &[f32]) -> DeviceBuffer {
    let b = DeviceBuffer::alloc(2 * values.len()).unwrap();
    let bytes: Vec<_> = values
        .iter()
        .flat_map(|x| ((x.to_bits() >> 16) as u16).to_le_bytes())
        .collect();
    copy_to_device_sync(b.as_device_ptr(), &bytes).unwrap();
    b
}
fn upload(bytes: &[u8]) -> DeviceBuffer {
    let b = DeviceBuffer::alloc(bytes.len()).unwrap();
    copy_to_device_sync(b.as_device_ptr(), bytes).unwrap();
    b
}
fn bytes(b: &DeviceBuffer, len: usize) -> Vec<u8> {
    let mut out = vec![0; len];
    copy_from_device_sync(&mut out, b.as_device_ptr()).unwrap();
    out
}
fn noise(len: usize, seed: usize) -> Vec<f32> {
    (0..len)
        .map(|i| ((i * 71 + i / 509 * 13 + seed * 37) % 509) as f32 / 32. - 8.)
        .collect()
}
/// A tile whose row `r` follows row `parents[r]`; the anchor's parent is -1.
fn tile(pos: i32, parents: &[i32]) -> Step {
    let mut step = Step {
        pos,
        rows: parents.len() as i32,
        ..Default::default()
    };
    for r in 0..STEP_ROWS {
        step.anc[r] = [r as u8; STEP_ROWS];
        let Some(&parent) = parents.get(r) else {
            continue;
        };
        step.parent[r] = parent;
        if parent >= 0 {
            let depth = step.depth[parent as usize] as usize + 1;
            step.depth[r] = depth as i32;
            step.anc[r] = step.anc[parent as usize];
            step.anc[r][depth..].fill(r as u8);
        }
    }
    step
}
fn upload_step(step: &Step) -> DeviceBuffer {
    upload(step_bytes(step))
}
fn step_bytes(step: &Step) -> &[u8] {
    // SAFETY: Step is padding-free plain data.
    unsafe {
        std::slice::from_raw_parts(std::ptr::from_ref(step).cast(), std::mem::size_of::<Step>())
    }
}
fn first(b: &DeviceBuffer) -> f32 {
    at(b, 0)
}
fn at(b: &DeviceBuffer, index: usize) -> f32 {
    let mut bytes = [0; 2];
    copy_from_device_sync(&mut bytes, b.as_device_ptr() + index as u64 * 2).unwrap();
    f32::from_bits((u16::from_le_bytes(bytes) as u32) << 16)
}

#[test]
fn muse_glimmer_causal_tile_across_wraps() {
    let (_gpu, _ctx) = context();
    let s = CudaStream::new().unwrap();
    let m = MuseGlimmerKernels::load().unwrap();
    let q = buffer(&vec![0.; 8 * 4096]);
    let out = buffer(&vec![0.; 8 * 4096]);
    let k = buffer(&vec![1.; 8 * 256]);
    let mut tile = vec![0.; 8 * 256];
    for row in tile.chunks_mut(256) {
        row[..128].fill(4096.);
        row[128..].fill(-8192.);
    }
    let v = buffer(&tile);
    const CAP: usize = 2048 + 7;
    for pos in [CAP - 4, 3 * CAP - 4] {
        let keys = buffer(&vec![0.; CAP * 256]);
        let mut history = vec![0.; CAP * 256];
        // Oldest key in row zero's window expires before row one.
        history[((pos - 2047) % CAP) * 256] = 16384.;
        let values = buffer(&history);
        m.qkv(
            &s,
            q.as_device_ptr(),
            k.as_device_ptr(),
            v.as_device_ptr(),
            keys.as_device_ptr(),
            values.as_device_ptr(),
            pos as u32,
            CAP as u32,
            500000.,
            8,
        )
        .unwrap();
        m.attention(
            &s,
            q.as_device_ptr(),
            keys.as_device_ptr(),
            values.as_device_ptr(),
            q.as_device_ptr(),
            out.as_device_ptr(),
            pos as u32,
            CAP as u32,
            2048,
            8,
        )
        .unwrap();
        s.synchronize().unwrap();
        let angle = pos as f32;
        assert!((at(&keys, pos % CAP * 256) - (angle.cos() - angle.sin())).abs() < 0.01);
        for row in 0..8 {
            let count = (row + 1) as f32;
            for h in 0..32 {
                let expected = if h >= 16 {
                    -2. * count
                } else if row == 0 {
                    5.
                } else {
                    count
                };
                assert_eq!(at(&out, row * 4096 + h * 128), expected);
            }
        }
    }
}

#[test]
fn muse_glimmer_branch_skips_sibling_keys_across_ring_wrap() {
    let (_gpu, _ctx) = context();
    let s = CudaStream::new().unwrap();
    let m = MuseGlimmerKernels::load().unwrap();
    // [anchor, A, B, C, alt-A, alt-B]. Uniform attention, sigmoid gate = 1/2.
    let q = buffer(&vec![0.; 6 * 4096]);
    let k = buffer(&vec![1.; 6 * 256]);
    let v = buffer(
        &[2., 4., 6., 8., 10., 12.]
            .into_iter()
            .flat_map(|x| [x; 256])
            .collect::<Vec<_>>(),
    );
    let keys = buffer(&[0.; 16 * 256]);
    let values = buffer(&[0.; 16 * 256]);
    let out = buffer(&[0.; 6 * 4096]);
    let step = upload_step(&tile(13, &[-1, 0, 1, 2, 0, 4]));
    m.step_attention(
        &s,
        q.as_device_ptr(),
        k.as_device_ptr(),
        v.as_device_ptr(),
        keys.as_device_ptr(),
        values.as_device_ptr(),
        q.as_device_ptr(),
        out.as_device_ptr(),
        step.as_device_ptr(),
        16,
        500000.,
        4,
        6,
    )
    .unwrap();
    s.synchronize().unwrap();
    for (i, expected) in [0.25, 0.75, 1.5, 2.5, 1.5, 3.].into_iter().enumerate() {
        assert_eq!(at(&out, i * 4096), expected);
    }
    // Siblings use the same RoPE position, but occupy distinct physical slots.
    assert_eq!(at(&keys, 14 * 256), at(&keys, 256));
}

#[test]
fn muse_glimmer_window_boundary() {
    let (_gpu, _ctx) = context();
    let s = CudaStream::new().unwrap();
    let m = MuseGlimmerKernels::load().unwrap();
    let z = buffer(&vec![0.; 4096]);
    let keys = buffer(&vec![0.; 2049 * 256]);
    let mut vals = vec![0.; 2049 * 256];
    vals[..128].fill(4096.);
    let values = buffer(&vals);
    let out = buffer(&vec![0.; 4096]);
    for (window, want) in [(0, 1.), (2048, 0.)] {
        m.attention(
            &s,
            z.as_device_ptr(),
            keys.as_device_ptr(),
            values.as_device_ptr(),
            z.as_device_ptr(),
            out.as_device_ptr(),
            2048,
            2049,
            window,
            1,
        )
        .unwrap();
        s.synchronize().unwrap();
        // Uniform attention on 2049 keys, followed by sigmoid(0).
        assert_eq!(first(&out), want);
    }
}

#[test]
fn muse_glimmer_scaled_input_norm_and_logits() {
    let (_gpu, _ctx) = context();
    let s = CudaStream::new().unwrap();
    let m = MuseGlimmerKernels::load().unwrap();
    let x = buffer(&[3.; 256]);
    let w = buffer(&[0.5; 256]);
    let out = buffer(&[0.; 256]);
    m.norm(
        &s,
        x.as_device_ptr(),
        w.as_device_ptr(),
        out.as_device_ptr(),
        256,
        1,
        1e-5,
        true,
        false,
    )
    .unwrap();
    s.synchronize().unwrap();
    assert_eq!(first(&out), 1.5);
    // amax / (6 * input_scale) = 1; global scale folded into the linear.
    m.quantize(&s, x.as_device_ptr(), out.as_device_ptr(), 256, 0.5)
        .unwrap();
    s.synchronize().unwrap();
    assert_eq!(first(&out), 6.);
    let mut data = [0.; 256];
    data[..5].copy_from_slice(&[3., -0.75, 0.125, 0.375, 2.5]);
    data[16] = 4096.;
    let mixed = buffer(&data);
    for (scale, factor) in [(0.5, 1.), (0.25, 2.)] {
        m.quantize(&s, mixed.as_device_ptr(), out.as_device_ptr(), 256, scale)
            .unwrap();
        s.synchronize().unwrap();
        // Ties round to even E2M1. E4M3 block scales saturate at 448.
        for (i, expected) in [6., -1.5, 0., 1., 4.].into_iter().enumerate() {
            assert_eq!(at(&out, i), expected * factor);
        }
        assert_eq!(at(&out, 16), 6. * 448.);
    }
    let logits = DeviceBuffer::alloc(256 * 4).unwrap();
    m.logits(&s, x.as_device_ptr(), logits.as_device_ptr(), 256)
        .unwrap();
    s.synchronize().unwrap();
    let mut bytes = [0; 4];
    copy_from_device_sync(&mut bytes, logits.as_device_ptr()).unwrap();
    assert!((f32::from_le_bytes(bytes) - 20. * (3_f32 / 26_f32.sqrt() / 20.).tanh()).abs() < 1e-5);
}

#[test]
fn muse_glimmer_winners_breaks_capped_ties() {
    let (_gpu, _ctx) = context();
    let s = CudaStream::new().unwrap();
    let m = MuseGlimmerKernels::load().unwrap();
    let mut logits = vec![0.; 2048];
    // Both cap to 20, but the larger raw value is in the lower-numbered lane.
    logits[1025] = 4096.;
    logits[3] = 2048.;
    let head = buffer(&logits);
    let out = DeviceBuffer::alloc(4).unwrap();
    m.winners(&s, head.as_device_ptr(), out.as_device_ptr(), 2048, 1)
        .unwrap();
    s.synchronize().unwrap();
    let winner = i32::from_le_bytes(bytes(&out, 4).try_into().unwrap());
    assert_eq!(winner, 3);
}

#[test]
fn muse_glimmer_fused_kernels_match_separate_launches_at_every_width() {
    const K: usize = 6656;
    const N: usize = 64;
    let (_gpu, _ctx) = context();
    let s = CudaStream::new().unwrap();
    let m = MuseGlimmerKernels::load().unwrap();
    let alloc = |len: usize| DeviceBuffer::alloc(len).unwrap();
    let x = buffer(&noise(16 * K, 1));
    let w = upload(
        &(0..K * N)
            .map(|i| (i * 137 + i / 31) as u8)
            .collect::<Vec<_>>(),
    );
    let sc = upload(
        &(0..K * N / 8)
            .map(|i| (1 + i * 29 % 126) as u8)
            .collect::<Vec<_>>(),
    );
    let globals = [0.125f32, 0.375];
    let g = upload(&globals.map(f32::to_le_bytes).concat());
    let gains = [0.25f32, 0.5, 0.75, 1.];
    let scales = upload(&gains.map(f32::to_le_bytes).concat());
    let (xp, wp, scp) = (x.as_device_ptr(), w.as_device_ptr(), sc.as_device_ptr());
    let wide = (K * N / 2) as u64;
    let outs = [(); 6].map(|()| alloc(16 * N * 2));
    let [a, b, want, fused_a, fused_b, got] = outs.each_ref().map(|o| o.as_device_ptr());
    let quant = alloc(16 * K * 2);
    let other = alloc(16 * K * 2);
    let (k, n) = (K as i32, N as i32);
    for rows in 1..=16u32 {
        let len = rows as usize * N * 2;
        // BF16 projection has no 9..15-row kernels. Use the same scalar reference
        // for every fused width, including 16.
        let reference = |start: u64, width: i32, scale, out: u64| {
            let offset = start * K as u64 / 16;
            let (w, sc) = (wp + 8 * offset, scp + offset);
            for row in 0..u64::from(rows) {
                let src = xp + row * 2 * K as u64;
                let dst = out + row * 2 * width as u64;
                m.projection(&s, src, w, sc, scale, k, width, dst, 1, false)
                    .unwrap();
            }
        };
        let g0 = g.as_device_ptr();
        reference(0, n, g0, a);
        reference(N as u64, n, g0 + 4, b);
        let segments = Segments {
            w: wp,
            sc: scp,
            out: [fused_a, fused_b, 0, 0],
            g: [globals[0], globals[1], 0., 0.],
            end: [n, 2 * n, 0, 0],
            split: 2 * n,
            gap: 0,
        };
        m.fused(&s, xp, segments, k, rows).unwrap();
        s.synchronize().unwrap();
        assert_eq!(bytes(&outs[3], len), bytes(&outs[0], len), "rows={rows}");
        assert_eq!(bytes(&outs[4], len), bytes(&outs[1], len), "rows={rows}");
        // Unequal widths and scales expose a wrong stride or gain at each boundary.
        let four = Segments {
            out: [want, fused_a, fused_b, got],
            g: gains,
            end: [8, 64, 88, 128],
            ..segments
        };
        m.fused(&s, xp, four, k, rows).unwrap();
        let mut start = 0;
        for (i, end) in four.end.into_iter().enumerate() {
            let width = end - start;
            let scale = scales.as_device_ptr() + 4 * i as u64;
            reference(start as u64, width, scale, a);
            s.synchronize().unwrap();
            let size = 2 * rows as usize * width as usize;
            assert_eq!(
                bytes(&outs[i + 2], size),
                bytes(&outs[0], size),
                "rows={rows}, segment={i}"
            );
            start = end;
        }
        // A head that skips its middle 64 rows.
        let skipping = Segments {
            out: [got, 0, 0, 0],
            end: [n, 0, 0, 0],
            split: 24,
            gap: n,
            ..segments
        };
        m.fused(&s, xp, skipping, k, rows).unwrap();
        reference(0, 24, g0, fused_a);
        reference(24 + N as u64, 40, g0, fused_b);
        s.synchronize().unwrap();
        let left = bytes(&outs[3], 48 * rows as usize);
        let right = bytes(&outs[4], 80 * rows as usize);
        for (i, row) in bytes(&outs[5], len).as_chunks::<128>().0.iter().enumerate() {
            assert_eq!(&row[..48], &left[i * 48..][..48], "rows={rows}, row={i}");
            assert_eq!(&row[48..], &right[i * 80..][..80], "rows={rows}, row={i}");
        }
        // Gate, up and SwiGLU.
        m.pack_int(&s, xp, quant.as_device_ptr(), K as u32, rows, 0.5)
            .unwrap();
        let quant = quant.as_device_ptr();
        m.projection(&s, quant, wp, scp, g0, k, n, a, rows, true)
            .unwrap();
        let (up, up_sc) = (wp + wide, scp + wide / 8);
        let swiglu = || {
            s.synchronize().unwrap();
            let values = |b: &DeviceBuffer| -> Vec<f32> {
                bytes(b, len)
                    .as_chunks()
                    .0
                    .iter()
                    .map(|c| f32::from_bits(u32::from(u16::from_le_bytes(*c)) << 16))
                    .collect()
            };
            // Full 19968-column rows, as the engine's kernel expects.
            let pad = |v: Vec<f32>| buffer(&[v, vec![0.; 19968 - rows as usize * N]].concat());
            let (gate, up) = (pad(values(&outs[0])), pad(values(&outs[1])));
            m.swiglu(&s, gate.as_device_ptr(), up.as_device_ptr(), 1)
                .unwrap();
            s.synchronize().unwrap();
            bytes(&gate, len)
        };
        let gate_up = GateUp {
            x: [quant; 2],
            w: [wp, wp + wide],
            sc: [scp, scp + wide / 8],
            g: globals,
            k,
            n,
            out: want,
        };
        // Different input scales require separate packed rows for gate and up.
        m.pack_int(&s, xp, other.as_device_ptr(), K as u32, rows, 0.3)
            .unwrap();
        for shared in [true, false] {
            let second = if shared { quant } else { other.as_device_ptr() };
            m.projection(&s, second, up, up_sc, g0 + 4, k, n, b, rows, true)
                .unwrap();
            let inputs = GateUp {
                x: [quant, second],
                ..gate_up
            };
            m.gate_up(&s, inputs, rows).unwrap();
            let reference_bytes = swiglu();
            let got_bytes = bytes(&outs[2], len);
            assert_eq!(got_bytes, reference_bytes, "rows={rows}, shared={shared}");
        }
        if rows == 16 {
            m.projection(&s, xp, wp, scp, g0, k, n, a, rows, false)
                .unwrap();
            m.projection(&s, xp, up, up_sc, g0 + 4, k, n, b, rows, false)
                .unwrap();
            m.draft_mlp(&s, xp, gate_up.w, gate_up.sc, globals, k, n, want, 0)
                .unwrap();
            let expected = swiglu();
            assert_eq!(expected, bytes(&outs[2], len));
            // These are the last uses of the sibling matrices; stripe both in place.
            let tmp = alloc(wide as usize);
            let group = m
                .stripe_projection(
                    &s,
                    [wp, scp],
                    K as u32,
                    2 * N as u32,
                    tmp.as_device_ptr(),
                    wide as usize,
                )
                .unwrap();
            assert_eq!(group, 64);
            m.draft_mlp(&s, xp, gate_up.w, gate_up.sc, globals, k, n, got, group)
                .unwrap();
            s.synchronize().unwrap();
            assert!(expected == bytes(&outs[5], len), "striped draft gate/up");
        }
    }
}

#[test]
fn muse_glimmer_fused_norms_match_separate_launches_at_every_width() {
    const H: usize = 6656;
    let (_gpu, _ctx) = context();
    let s = CudaStream::new().unwrap();
    let m = MuseGlimmerKernels::load().unwrap();
    let alloc = |len: usize| DeviceBuffer::alloc(len).unwrap();
    let branch = buffer(&noise(16 * H, 2));
    let weight = |seed| buffer(&noise(H, seed).iter().map(|x| x / 64.).collect::<Vec<_>>());
    let (post, next) = (weight(3), weight(4));
    let start = noise(16 * H, 5);
    let table = upload(
        &(0..40 * H / 2)
            .map(|i| (i * 151 + i / 29) as u8)
            .collect::<Vec<_>>(),
    );
    let scales = upload(
        &(0..40 * H / 16)
            .map(|i| (64 + i * 7 % 60) as u8)
            .collect::<Vec<_>>(),
    );
    let [norm, want_norm] = [(); 2].map(|()| alloc(16 * H * 2));
    let packed = [(); 4].map(|()| alloc(16 * H * 2));
    let taps = alloc(16 * 5 * H * 2);
    let globals = [0.02f32, 0.005];
    for rows in 1..=16u32 {
        let len = rows as usize * H * 2;
        let (x, want) = (buffer(&start), buffer(&start));
        let (xp, np) = (x.as_device_ptr(), norm.as_device_ptr());
        let (wantp, wnp) = (want.as_device_ptr(), want_norm.as_device_ptr());
        let h = H as u32;
        let check = |what: &str| {
            for (i, global) in globals.into_iter().enumerate() {
                let out = packed[2 + i].as_device_ptr();
                m.pack_int(&s, wnp, out, h, rows, global).unwrap();
            }
            s.synchronize().unwrap();
            assert_eq!(bytes(&x, len), bytes(&want, len), "{what} rows={rows}");
            assert_eq!(
                bytes(&norm, len),
                bytes(&want_norm, len),
                "{what} rows={rows}"
            );
            for i in 0..2 {
                let size = len / 8 * 5; // Bytes plus one f32 per sixteen.
                assert_eq!(bytes(&packed[i], size), bytes(&packed[2 + i], size));
            }
        };
        let out = NormOut {
            w: next.as_device_ptr(),
            out: np,
            tap: taps.as_device_ptr() + 2 * 2 * H as u64,
            packed: [packed[0].as_device_ptr(), packed[1].as_device_ptr()],
            global: globals,
            centered: 1.,
        };
        let (b, p, w) = (
            branch.as_device_ptr(),
            post.as_device_ptr(),
            next.as_device_ptr(),
        );
        m.residual_norm(&s, b, p, xp, out, rows).unwrap();
        m.norm(&s, b, p, wantp, h, rows, 1e-8, true, true).unwrap();
        m.norm(&s, wantp, w, wnp, h, rows, 1e-5, true, false)
            .unwrap();
        check("residual");
        for row in 0..rows as usize {
            let mut tap = vec![0; 2 * H];
            let at = taps.as_device_ptr() + ((row * 5 + 2) * 2 * H) as u64;
            copy_from_device_sync(&mut tap, at).unwrap();
            assert_eq!(tap, bytes(&x, len)[row * 2 * H..][..2 * H]);
        }
        let mut ids = [0; 32];
        for (i, id) in ids.iter_mut().enumerate() {
            *id = (i * 7 % 40) as i32;
        }
        let (t, sc) = (table.as_device_ptr(), scales.as_device_ptr());
        let host: Vec<f32> = {
            let (t, sc) = (bytes(&table, 40 * H / 2), bytes(&scales, 40 * H / 16));
            let e2m1 = [0f32, 0.5, 1., 1.5, 2., 3., 4., 6.];
            ids[..rows as usize]
                .iter()
                .flat_map(|&id| (0..H).map(move |j| id as usize * H + j))
                .map(|j| {
                    let nibble = t[j / 2] >> (j % 2 * 4) & 15;
                    let scale = sc[j / 16];
                    let scale =
                        (1. + f32::from(scale & 7) / 8.) * 2f32.powi(i32::from(scale >> 3) - 7);
                    let sign = if nibble & 8 == 0 { 1. } else { -1. };
                    sign * e2m1[usize::from(nibble & 7)] * scale
                })
                .collect()
        };
        // At most five significant bits, so BF16 holds every product exactly.
        let raw = buffer(&host);
        m.norm(
            &s,
            raw.as_device_ptr(),
            0,
            wantp,
            h,
            rows,
            1e-5,
            false,
            false,
        )
        .unwrap();
        m.norm(&s, wantp, w, wnp, h, rows, 1e-5, true, false)
            .unwrap();
        let tokens = upload(&ids.map(i32::to_le_bytes).concat());
        for device in [0, tokens.as_device_ptr()] {
            let ids = if device == 0 { ids } else { [0; 32] };
            m.embed_norm(&s, device, ids, t, sc, 1., xp, out, rows)
                .unwrap();
            check("embed");
        }
    }
}

#[test]
fn muse_adapter_residual_norm() {
    const H: usize = 6656;
    // Round finite test values to nearest BF16, ties to even.
    fn bf(x: f32) -> f32 {
        let bits = x.to_bits();
        f32::from_bits((bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000)
    }
    fn inv_rms(row: &[f32], eps: f32) -> f32 {
        let sum: f64 = row.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
        ((sum / H as f64) as f32 + eps).sqrt().recip()
    }
    let (_gpu, _ctx) = context();
    let s = CudaStream::new().unwrap();
    let m = MuseGlimmerKernels::load().unwrap();
    // Cycle through -6..=6 exactly 512 times, shifting each thread's successive loads.
    // The branch, residual and weights are exactly representable in BF16; v is not.
    fn columns(f: impl Fn(usize) -> f32) -> Vec<f32> {
        (0..H).map(|j| f((j + j / 832) % 13)).collect()
    }
    let v = columns(|j| (j as f32 - 6.) / (512. * 182_f32).sqrt());
    let post = columns(|j| (j as f32 - 6.) / 16.);
    let next = columns(|j| ((3 * j % 13) as f32 - 5.) / 8.);
    let (p, w) = (buffer(&post), buffer(&next));
    for rows in [1, 16, 33, 512] {
        let mut branch = Vec::new();
        let mut start = Vec::new();
        for r in 0..rows {
            branch.extend(columns(|j| (((5 * j + r) % 13) as f32 - 5.) / 4.));
            start.extend(columns(|j| (((j + 3 * r) % 13) as f32 - 6.) / 16.));
        }
        // A zero-strength edit must preserve even the sign of a zero residual.
        branch[1] = -0.;
        start[1] = -0.;
        let b = buffer(&branch);
        let len = rows * H * 2;
        let alloc = |size| DeviceBuffer::alloc(size).unwrap();
        let norm = alloc(len);
        let taps = alloc(5 * len);
        let packed = [alloc(len), alloc(len)];
        for strength in [0_f32, 0.375, 1.] {
            // Deliberately only float-aligned, like the second unpadded pair.
            let mut data = vec![0; 4];
            data.extend(v.iter().flat_map(|x| x.to_le_bytes()));
            data.extend(strength.to_le_bytes());
            let pair = upload(&data);
            for centered in [0., 1.] {
                let out = NormOut {
                    w: w.as_device_ptr(),
                    out: norm.as_device_ptr(),
                    tap: taps.as_device_ptr() + (2 * H) as u64,
                    packed: packed.each_ref().map(DeviceBuffer::as_device_ptr),
                    global: [0.02, 0.005],
                    centered,
                };
                let run = |first: usize, edit: bool| {
                    let x = buffer(&start[first * H..]);
                    let bp = b.as_device_ptr() + (first * H * 2) as u64;
                    let (pp, xp) = (p.as_device_ptr(), x.as_device_ptr());
                    let n = (rows - first) as u32;
                    if edit {
                        m.edited_residual_norm(&s, bp, pp, xp, out, n, pair.as_device_ptr() + 4)
                            .unwrap();
                    } else {
                        m.residual_norm(&s, bp, pp, xp, out, n).unwrap();
                    }
                    s.synchronize().unwrap();
                    let size = n as usize * H * 2;
                    (bytes(&x, size), bytes(&norm, size))
                };
                let (residual, normalized) = run(0, true);
                let tap = bytes(&taps, 5 * len);
                for r in 0..rows {
                    let offset = 2 * r * H;
                    let residual_row = &residual[offset..][..2 * H];
                    let tap_row = &tap[5 * offset + 2 * H..][..2 * H];
                    assert_eq!(tap_row, residual_row);

                    // Independent scalar reference: accumulate in f64, round only at
                    // the original post-norm, residual add and next-norm boundaries.
                    let a = &branch[r * H..][..H];
                    let dot: f64 = a.iter().zip(&v).map(|(x, y)| f64::from(x * y)).sum();
                    let scale = strength * dot as f32;
                    let mut row: Vec<_> = a.iter().zip(&v).map(|(x, y)| x - y * scale).collect();
                    let inv = inv_rms(&row, 1e-8);
                    for j in 0..H {
                        row[j] = bf(start[r * H + j] + bf(row[j] * inv * (1. + post[j])));
                    }
                    let inv = inv_rms(&row, 1e-5);
                    for j in 0..H {
                        let at = offset + 2 * j;
                        let read = |data: &[u8]| f32::from_le_bytes([0, 0, data[at], data[at + 1]]);
                        let expected = bf(row[j] * inv * (next[j] + centered));
                        assert_eq!(read(&residual), row[j], "row={r} j={j} s={strength}");
                        assert_eq!(read(&normalized), expected, "row={r} j={j} s={strength}");
                    }
                }
                if rows <= 16 {
                    let want = alloc(len);
                    for (dst, global) in packed.iter().zip(out.global) {
                        let dst_ptr = want.as_device_ptr();
                        m.pack_int(&s, out.out, dst_ptr, H as u32, rows as u32, global)
                            .unwrap();
                        s.synchronize().unwrap();
                        assert_eq!(bytes(dst, len * 5 / 8), bytes(&want, len * 5 / 8));
                    }
                }
                if rows > 1 {
                    let (x, y) = run(rows - 1, true);
                    assert_eq!(x, residual[len - 2 * H..]);
                    assert_eq!(y, normalized[len - 2 * H..]);
                }
                if strength == 0. {
                    let (x, y) = run(0, false);
                    assert_eq!(&residual[2..4], &x[2..4]);
                    assert_eq!((residual, normalized), (x, y));
                }
            }
        }
    }
}

#[test]
fn muse_glimmer_step_attention_matches_causal_tiles_and_sequential_branches() {
    const CAP: usize = 512 + 47;
    let (_gpu, _ctx) = context();
    let s = CudaStream::new().unwrap();
    let m = MuseGlimmerKernels::load().unwrap();
    let inputs = [(16 * 4096, 6), (16 * 256, 7), (16 * 256, 8), (16 * 4096, 9)];
    let [q, k, v, gate] = inputs.map(|(len, seed)| noise(len, seed));
    let history = [10, 11].map(|seed| {
        noise(CAP * 256, seed)
            .iter()
            .map(|x| x / 8.)
            .collect::<Vec<_>>()
    });
    let out = buffer(&[0.; 16 * 4096]);
    let op = out.as_device_ptr();
    let parents = [-1, 0, 0, 1, 2, 2, 4, 5, 6, 8, 8, 10, 11, 12, 12, 14];
    // Short contexts, a wrap inside the tile, and rings that wrapped before.
    for (pos, window) in [
        (3, 0),
        (500, 0),
        (CAP - 5, 512),
        (CAP - 1, 512),
        (4 * CAP + 77, 512),
    ] {
        for rows in 1..=16usize {
            let run = |step: Option<&Step>, pick: &[usize]| {
                let select = |x: &[f32], n: usize| {
                    buffer(
                        &pick
                            .iter()
                            .flat_map(|r| &x[r * n..][..n])
                            .copied()
                            .collect::<Vec<_>>(),
                    )
                };
                let (q, gate) = (select(&q, 4096), select(&gate, 4096));
                let (k, v) = (select(&k, 256), select(&v, 256));
                let [keys, values] = history.each_ref().map(|h| buffer(h));
                let [q, k, v, gate, keys, values] =
                    [&q, &k, &v, &gate, &keys, &values].map(|b| b.as_device_ptr());
                let (n, cap) = (pick.len() as u32, CAP as u32);
                if let Some(step) = step {
                    let step = upload_step(step);
                    let sp = step.as_device_ptr();
                    m.step_attention(&s, q, k, v, keys, values, gate, op, sp, cap, 1e4, window, n)
                        .unwrap();
                    s.synchronize().unwrap();
                } else {
                    m.qkv(&s, q, k, v, keys, values, pos as u32, cap, 1e4, n)
                        .unwrap();
                    m.attention(&s, q, keys, values, gate, op, pos as u32, cap, window, n)
                        .unwrap();
                    s.synchronize().unwrap();
                }
                bytes(&out, n as usize * 8192)
            };
            let all: Vec<_> = (0..rows).collect();
            let chain: Vec<_> = (0..rows as i32).map(|r| r - 1).collect();
            let got = run(Some(&tile(pos as i32, &chain)), &all);
            assert!(got == run(None, &all), "chain pos={pos}, rows={rows}");
            if rows != 16 {
                continue;
            }
            let tree = tile(pos as i32, &parents);
            let got = run(Some(&tree), &all);
            for leaf in 0..16 {
                let path: Vec<_> = (0..=tree.depth[leaf] as usize)
                    .map(|d| tree.anc[leaf][d].into())
                    .collect();
                let want = run(None, &path);
                let last = &want[(path.len() - 1) * 8192..];
                assert!(
                    &got[leaf * 8192..][..8192] == last,
                    "leaf={leaf}, pos={pos}"
                );
            }
        }
    }
}

#[test]
fn muse_glimmer_commit_relocates_alternates_across_ring_wraps() {
    let (_gpu, _ctx) = context();
    let s = CudaStream::new().unwrap();
    let m = MuseGlimmerKernels::load().unwrap();
    const CAPS: [usize; 2] = [40, 64];
    const TAP: usize = 5 * 6656;
    // Every row holds its slot and column, exactly representable in BF16 separately.
    let ring = |cap: usize, sign: f32| -> Vec<f32> {
        (0..cap * 256)
            .map(|i| sign * (i / 256 + i % 2 * 100) as f32)
            .collect()
    };
    for path in [
        vec![0, 2, 5, 7, 9, 15],
        vec![0, 1, 2, 4],
        (0..16).collect(),
        vec![0, 15],
        vec![0],
    ] {
        for base in [3usize, 33, 60, 119] {
            let hosts: Vec<_> = CAPS.map(|c| [ring(c, 1.), ring(c, -1.)]).concat();
            let rings: Vec<_> = hosts.iter().map(|h| buffer(h)).collect();
            let table = [0, 1].map(|i| Ring {
                kv: [
                    rings[2 * i].as_device_ptr(),
                    rings[2 * i + 1].as_device_ptr(),
                ],
                capacity: CAPS[i] as i32,
                format: 0,
            });
            let table = upload(
                &table
                    .iter()
                    .flat_map(|r| [r.kv[0], r.kv[1], r.capacity as u64]) // BF16
                    .flat_map(u64::to_le_bytes)
                    .collect::<Vec<_>>(),
            );
            let tap_host: Vec<_> = (0..16 * TAP)
                .map(|i| (i / TAP + i % 7 * 16) as f32)
                .collect();
            let taps = buffer(&tap_host);
            let step = upload_step(&Step::default());
            let mut begin = Begin {
                base: base as i32,
                keep: path.len() as i32,
                ..Default::default()
            };
            for (dst, &row) in begin.path.iter_mut().zip(&path) {
                *dst = row;
            }
            let sp = step.as_device_ptr();
            m.begin(&s, sp, begin).unwrap();
            m.commit(&s, sp, table.as_device_ptr(), 2, taps.as_device_ptr())
                .unwrap();
            s.synchronize().unwrap();
            let moved = |host: &[f32], width: usize, base: usize, cap: usize| {
                let mut want = host.to_vec();
                for (dst, &src) in path.iter().enumerate() {
                    let [src, dst] = [src as usize, dst].map(|r| (base + r) % cap * width);
                    want[dst..dst + width].copy_from_slice(&host[src..src + width]);
                }
                bytes(&buffer(&want), want.len() * 2)
            };
            for (i, host) in hosts.iter().enumerate() {
                let want = moved(host, 256, base, CAPS[i / 2]);
                assert!(
                    bytes(&rings[i], want.len()) == want,
                    "ring {i}, base {base}, {path:?}"
                );
            }
            let want = moved(&tap_host, TAP, 0, 16);
            assert!(
                bytes(&taps, want.len()) == want,
                "taps, base {base}, {path:?}"
            );
        }
    }
}

/// The engine's decode attention: grouped, on a device tile, over BF16 or NVFP4 KV.
#[test]
fn muse_glimmer_grouped_step_attention_is_exact_in_both_kv_formats() {
    const CAP: usize = 512 + 47;
    let (_gpu, _ctx) = context();
    let s = CudaStream::new().unwrap();
    let m = MuseGlimmerKernels::load().unwrap();
    let inputs = [(16 * 4096, 6), (16 * 256, 7), (16 * 256, 8), (16 * 4096, 9)];
    let [q, k, v, gate] = inputs.map(|(len, seed)| noise(len, seed));
    let history = [10, 11].map(|seed| {
        let x = noise(CAP * 256, seed);
        x.iter().map(|x| x / 8.).collect::<Vec<_>>()
    });
    let out = buffer(&[0.; 16 * 4096]);
    let partials = DeviceBuffer::alloc(MuseGlimmerKernels::partial_bytes(16, 8)).unwrap();
    let parents = [-1, 0, 0, 1, 2, 2, 4, 5, 6, 8, 8, 10, 11, 12, 12, 14];
    for (pos, window) in [(3, 0), (500, 0), (CAP - 5, 512), (4 * CAP + 77, 512)] {
        for format in [KvFormat::Bf16, KvFormat::Nvfp4] {
            let nvfp4 = format == KvFormat::Nvfp4;
            let theta = if nvfp4 { 0. } else { 1e4 };
            // Rows `pick` of the inputs, through `step` or as a causal tile.
            let run = |step: Option<&Step>, pick: &[usize], reference: bool| {
                let select = |x: &[f32], n: usize| {
                    let rows = pick.iter().flat_map(|r| &x[r * n..][..n]);
                    buffer(&rows.copied().collect::<Vec<_>>())
                };
                let (q, gate) = (select(&q, 4096), select(&gate, 4096));
                let (k, v) = (select(&k, 256), select(&v, 256));
                let mut planes = history.each_ref().map(|h| buffer(h));
                if nvfp4 {
                    planes = planes.map(|bf| {
                        let plane = DeviceBuffer::alloc(format.plane_bytes(CAP)).unwrap();
                        let (x, y, cap) = (bf.as_device_ptr(), plane.as_device_ptr(), CAP as u32);
                        m.pack_kv(&s, x, y, 0, 0, cap, cap).unwrap();
                        s.synchronize().unwrap();
                        plane
                    });
                }
                let [keys, values] = planes.each_ref().map(|b| b.as_device_ptr());
                let [q, k, v, gate] = [&q, &k, &v, &gate].map(|b| b.as_device_ptr());
                let (n, cap, op) = (pick.len() as u32, CAP as u32, out.as_device_ptr());
                let device = step.map(upload_step);
                let sp = device.as_ref().map_or(0, |d| d.as_device_ptr());
                let p = pos as u32;
                if reference {
                    m.step_attention(
                        &s, q, k, v, keys, values, gate, op, sp, cap, theta, window, n,
                    )
                    .unwrap();
                    s.synchronize().unwrap();
                    return bytes(&out, n as usize * 8192);
                }
                if nvfp4 {
                    m.qkv(&s, q, k, v, k, v, 0, n, 0., n).unwrap();
                    m.pack_kv(&s, k, keys, sp, p, cap, n).unwrap();
                    m.pack_kv(&s, v, values, sp, p, cap, n).unwrap();
                } else if sp != 0 {
                    m.step_qkv(&s, q, k, v, keys, values, sp, cap, theta, n)
                        .unwrap();
                } else {
                    m.qkv(&s, q, k, v, keys, values, p, cap, theta, n).unwrap();
                }
                let a = Attention {
                    q,
                    keys,
                    values,
                    gate,
                    out: op,
                    partials: partials.as_device_ptr(),
                    step: sp,
                    pos: pos as i32,
                    capacity: cap as i32,
                    window: window as i32,
                };
                m.gqa_attention(&s, &a, format, n, true).unwrap();
                s.synchronize().unwrap();
                bytes(&out, n as usize * 8192)
            };
            for rows in [1usize, 2, 7, 16] {
                let all: Vec<_> = (0..rows).collect();
                let tree = tile(pos as i32, &parents[..rows]);
                let got = run(Some(&tree), &all, false);
                if !nvfp4 {
                    assert!(
                        got == run(Some(&tree), &all, true),
                        "pos={pos}, rows={rows}"
                    );
                }
                // Every leaf must see only its own ancestors.
                for leaf in 0..rows {
                    let path: Vec<_> = (0..=tree.depth[leaf] as usize)
                        .map(|d| tree.anc[leaf][d].into())
                        .collect();
                    let want = run(None, &path, false);
                    assert!(
                        got[leaf * 8192..][..8192] == want[(path.len() - 1) * 8192..],
                        "leaf={leaf}, pos={pos}, {format:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn muse_glimmer_commit_moves_nvfp4_rows() {
    let (_gpu, _ctx) = context();
    let s = CudaStream::new().unwrap();
    let m = MuseGlimmerKernels::load().unwrap();
    const CAP: usize = 40;
    let format = KvFormat::Nvfp4;
    let host: Vec<u8> = (0..format.plane_bytes(CAP))
        .map(|i| (i * 31 + i / 251) as u8)
        .collect();
    for path in [vec![0, 2, 5, 7, 9, 15], vec![0, 15], vec![0, 1]] {
        for base in [3usize, 33] {
            let planes = [upload(&host), upload(&host)];
            let ring = Ring {
                kv: planes.each_ref().map(|p| p.as_device_ptr()),
                capacity: CAP as i32,
                format: format as i32,
            };
            let mut table = ring.kv.map(u64::to_le_bytes).concat();
            table.extend([ring.capacity, ring.format].map(i32::to_le_bytes).concat());
            let (table, step) = (upload(&table), upload_step(&Step::default()));
            let mut begin = Begin {
                base: base as i32,
                keep: path.len() as i32,
                ..Default::default()
            };
            for (dst, &row) in begin.path.iter_mut().zip(&path) {
                *dst = row;
            }
            m.begin(&s, step.as_device_ptr(), begin).unwrap();
            m.commit(&s, step.as_device_ptr(), table.as_device_ptr(), 1, 0)
                .unwrap();
            s.synchronize().unwrap();
            let mut want = host.clone();
            for (dst, &src) in path.iter().enumerate() {
                let parts = |row: usize| format.slot_parts((base + row) % CAP, CAP);
                for ((from, n), (to, _)) in parts(src as usize).into_iter().zip(parts(dst)) {
                    want[to..to + n].copy_from_slice(&host[from..from + n]);
                }
            }
            for plane in &planes {
                assert!(bytes(plane, want.len()) == want, "base {base}, {path:?}");
            }
        }
    }
}

#[test]
fn muse_glimmer_fast_rows_match_at_every_width() {
    use bare_cuda::muse_glimmer_kernels::FastProjection;
    let (_gpu, _ctx) = context();
    let s = CudaStream::new().unwrap();
    let m = MuseGlimmerKernels::load().unwrap();
    const N: usize = 128;
    for k in [256usize, 6656] {
        let x = buffer(&noise(16 * k, 1));
        let w = upload(
            &(0..k * N)
                .map(|i| (i * 137 + i / 31) as u8)
                .collect::<Vec<_>>(),
        );
        let sc = upload(
            &(0..k * N / 8)
                .map(|i| (1 + i * 29 % 126) as u8)
                .collect::<Vec<_>>(),
        );
        let g = upload(&0.125f32.to_le_bytes());
        let packed = DeviceBuffer::alloc(16 * k).unwrap();
        let out = DeviceBuffer::alloc(16 * N * 2).unwrap();
        let matrix = |i: u64| FastProjection {
            weights: w.as_device_ptr() + i * (k * N / 2) as u64,
            scales: sc.as_device_ptr() + i * (k * N / 16) as u64,
            global: g.as_device_ptr(),
            out: out.as_device_ptr(),
        };
        let seg = Segments {
            w: matrix(0).weights,
            sc: matrix(0).scales,
            out: [out.as_device_ptr(), 0, 0, 0],
            g: [0.125, 0., 0., 0.],
            end: [N as i32, 0, 0, 0],
            split: N as i32,
            gap: 0,
        };
        for op in 0..3 {
            let mut reference = Vec::new();
            for rows in (1..=16).rev() {
                if op == 0 {
                    m.step_fused(&s, x.as_device_ptr(), seg, k as i32, rows)
                        .unwrap();
                } else {
                    m.pack_nvfp4(
                        &s,
                        x.as_device_ptr(),
                        packed.as_device_ptr(),
                        k as u32,
                        rows,
                        0.125,
                    )
                    .unwrap();
                    m.fast_mlp(
                        &s,
                        packed.as_device_ptr(),
                        matrix(0),
                        (op == 1).then(|| matrix(1)),
                        k as u32,
                        N as u32,
                        rows,
                    )
                    .unwrap();
                }
                s.synchronize().unwrap();
                let got = bytes(&out, rows as usize * N * 2);
                if rows == 16 {
                    reference = got;
                } else {
                    assert!(got == reference[..got.len()], "op={op} k={k} rows={rows}");
                }
                copy_to_device_sync(out.as_device_ptr(), &vec![0; 16 * N * 2]).unwrap();
            }
        }
    }
}

#[test]
fn muse_glimmer_tree_parity() {
    tree_cases(false, false);
}

#[test]
#[ignore = "CUDA event sweep of split and shared attention including merge"]
fn muse_glimmer_tree_benchmark() {
    tree_cases(true, false);
}

#[test]
fn muse_glimmer_flash_tree_parity() {
    tree_cases(false, true);
}

#[test]
#[ignore = "CUDA event sweep including merge"]
fn muse_glimmer_flash_tree_benchmark() {
    tree_cases(true, true);
}

fn tree_cases(bench: bool, flash: bool) {
    use bare_cuda::CudaEvent;
    let (_gpu, _ctx) = context();
    let s = CudaStream::new().unwrap();
    let m = MuseGlimmerKernels::load().unwrap();
    let [q, gate] = [41, 52].map(|seed| buffer(&noise(64 * 4096, seed)));
    let out = DeviceBuffer::alloc(64 * 8192).unwrap();
    let partials = DeviceBuffer::alloc(MuseGlimmerKernels::partial_bytes(64, 12)).unwrap();
    let positions: &[i32] = if bench {
        &[64, 128, 256, 512, 2048, 8192, 32768]
    } else {
        &[
            0, 1, 7, 17, 31, 32, 64, 128, 2040, 2048, 2113, 2170, 4096, 8192,
        ]
    };
    let parents = [-1, 0, 0, 1, 2, 2, 4, 5, 6, 8, 8, 10, 11, 12, 12, 14];
    let chain: Vec<_> = (-1..15).collect();
    for window in [0, 2048] {
        let cap = if window == 0 {
            positions.last().unwrap() + 64
        } else {
            2175
        };
        let history = [33, 44].map(|seed| {
            let mut x = noise(cap as usize * 256, seed);
            for v in &mut x {
                *v /= 8.;
            }
            buffer(&x)
        });
        for format in [KvFormat::Bf16, KvFormat::Nvfp4] {
            let packed = (format == KvFormat::Nvfp4).then(|| {
                history.each_ref().map(|b| {
                    let d = DeviceBuffer::alloc(format.plane_bytes(cap as usize)).unwrap();
                    m.pack_kv(
                        &s,
                        b.as_device_ptr(),
                        d.as_device_ptr(),
                        0,
                        0,
                        cap as u32,
                        cap as u32,
                    )
                    .unwrap();
                    d
                })
            });
            let [keys, values] = packed
                .as_ref()
                .unwrap_or(&history)
                .each_ref()
                .map(|d| d.as_device_ptr());
            let reference =
                [(); 2].map(|_| DeviceBuffer::alloc(format.plane_bytes(cap as usize)).unwrap());
            for &pos in positions {
                for n in (1usize..=16).chain([32, 48, 64]) {
                    for kind in if n > 16 {
                        0..1
                    } else if bench {
                        1..2
                    } else {
                        0..3
                    } {
                        let path = (kind != 0).then(|| {
                            let mut step = tile(
                                pos,
                                if kind == 1 {
                                    &parents[..n]
                                } else {
                                    &chain[..n]
                                },
                            );
                            if kind == 1 {
                                for path in &mut step.anc[..n] {
                                    for slot in path {
                                        *slot = (n - 1 - *slot as usize) as u8;
                                    }
                                }
                            }
                            step
                        });
                        let device = path.as_ref().map(upload_step);
                        let a = Attention {
                            q: q.as_device_ptr(),
                            keys,
                            values,
                            gate: gate.as_device_ptr(),
                            out: out.as_device_ptr(),
                            partials: partials.as_device_ptr(),
                            step: device.as_ref().map_or(0, |d| d.as_device_ptr()),
                            pos: if kind == 0 { pos } else { 0 },
                            capacity: cap,
                            window,
                        };
                        let run = |tree: bool| {
                            if tree && flash {
                                m.flash_tree(&s, &a, format, n as u32).unwrap()
                            } else if tree
                                || (flash && format == KvFormat::Nvfp4 && (10..=16).contains(&n))
                            {
                                m.gqa_tree(&s, &a, format, n as u32).unwrap()
                            } else {
                                m.gqa_attention(&s, &a, format, n as u32, true).unwrap()
                            }
                        };
                        let read = |tree| {
                            run(tree);
                            s.synchronize().unwrap();
                            bytes(&out, n * 8192)
                        };
                        // Independently linearize each branch in physical KV, including
                        // both NVFP4 planes. M=1 sees no Step or sibling slots.
                        let single = |step: Option<&Step>| {
                            if step.is_some() {
                                for (dst, src) in reference.iter().zip([keys, values]) {
                                    bare_cuda::copy_device_async(
                                        dst.as_device_ptr(),
                                        src,
                                        format.plane_bytes(cap as usize),
                                        &s,
                                    )
                                    .unwrap();
                                }
                            }
                            for row in 0..n {
                                let mut one = Attention {
                                    q: a.q + row as u64 * 8192,
                                    gate: a.gate + row as u64 * 8192,
                                    out: a.out + row as u64 * 8192,
                                    step: 0,
                                    pos: pos + row as i32,
                                    ..a
                                };
                                if let Some(st) = step {
                                    one.pos = st.pos + st.depth[row];
                                    [one.keys, one.values] =
                                        reference.each_ref().map(|d| d.as_device_ptr());
                                    for d in 0..=st.depth[row] as usize {
                                        let src = ((st.pos + st.anc[row][d] as i32) % cap) as u64;
                                        let dst = ((st.pos + d as i32) % cap) as u64;
                                        for (to, from) in [(one.keys, keys), (one.values, values)] {
                                            let copy = |base: u64, len: u64| {
                                                bare_cuda::copy_device_async(
                                                    to + base + dst * len,
                                                    from + base + src * len,
                                                    len as usize,
                                                    &s,
                                                )
                                                .unwrap()
                                            };
                                            if format == KvFormat::Nvfp4 {
                                                copy(0, 128);
                                                copy(cap as u64 * 128, 16);
                                            } else {
                                                copy(0, 512);
                                            }
                                        }
                                    }
                                }
                                m.flash_tree(&s, &one, format, 1).unwrap();
                            }
                            s.synchronize().unwrap();
                            bytes(&out, n * 8192)
                        };
                        if flash && bench {
                            read(false);
                            read(true);
                        } else {
                            let want = if flash {
                                single(path.as_ref())
                            } else {
                                read(false)
                            };
                            copy_to_device_sync(a.out, &vec![0xff; n * 8192]).unwrap();
                            let got = read(true);
                            if flash {
                                assert!(got
                                    .as_chunks::<2>()
                                    .0
                                    .iter()
                                    .all(|x| u16::from_le_bytes(*x) & 0x7f80 != 0x7f80));
                            }
                            if let Some(i) = want.iter().zip(&got).position(|(a, b)| a != b) {
                                panic!(
                                    "{format:?} {window} {pos} {n} {kind} byte {i}: {} vs {}",
                                    want[i], got[i]
                                );
                            }
                            if !bench && kind == 1 && n == 16 && pos == 128 {
                                let graph = bare_cuda::CudaGraphExec::capture(&s, || {
                                    if flash {
                                        m.flash_tree(&s, &a, format, 16)
                                    } else {
                                        m.gqa_tree(&s, &a, format, 16)
                                    }
                                })
                                .unwrap();
                                for step in [tile(2170, &chain), tile(4096, &parents)] {
                                    copy_to_device_sync(a.step, step_bytes(&step)).unwrap();
                                    let expected = if flash {
                                        single(Some(&step))
                                    } else {
                                        read(false)
                                    };
                                    copy_to_device_sync(a.out, &vec![0xff; n * 8192]).unwrap();
                                    graph.launch(&s).unwrap();
                                    s.synchronize().unwrap();
                                    assert!(expected == bytes(&out, n * 8192));
                                }
                            }
                        }
                        if bench {
                            let time = |tree| {
                                let [start, end] = [(); 2].map(|_| CudaEvent::new().unwrap());
                                start.record(&s).unwrap();
                                for _ in 0..10 {
                                    run(tree);
                                }
                                end.record(&s).unwrap();
                                s.synchronize().unwrap();
                                end.elapsed_ms(&start).unwrap() * 100.
                            };
                            let [a, b, c, d] = [false, true, true, false].map(time);
                            println!(
                                "GQA {format:?} {window} {pos} {n} {:.3} {:.3}",
                                (a + d) / 2.,
                                (b + c) / 2.
                            );
                        }
                    }
                }
            }
        }
    }
}

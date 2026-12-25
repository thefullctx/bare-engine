//! Wide prefill tiles, grouped attention and FAST kernels of Muse Glimmer.
use bare_cuda::muse_glimmer_kernels::{
    Attention, FastProjection, GateUp, KvFormat, MlpLayout, MuseGlimmerKernels, Segments,
};
use bare_cuda::{
    copy_from_device_sync, copy_to_device_sync, CudaContext, CudaDevice, CudaStream, DeviceBuffer,
};

fn buffer(values: &[f32]) -> DeviceBuffer {
    let b = DeviceBuffer::alloc(2 * values.len()).unwrap();
    let bytes: Vec<_> = values
        .iter()
        .flat_map(|x| ((x.to_bits() >> 16) as u16).to_le_bytes())
        .collect();
    copy_to_device_sync(b.as_device_ptr(), &bytes).unwrap();
    b
}
fn buffer_u8(bytes: &[u8]) -> DeviceBuffer {
    let b = DeviceBuffer::alloc(bytes.len()).unwrap();
    copy_to_device_sync(b.as_device_ptr(), bytes).unwrap();
    b
}
/// Deterministic xorshift bytes.
fn random_bytes(n: usize, seed: u64) -> Vec<u8> {
    let mut x = seed | 1;
    (0..n.div_ceil(8))
        .flat_map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x.to_le_bytes()
        })
        .take(n)
        .collect()
}
fn random(n: usize) -> DeviceBuffer {
    buffer_u8(&random_bytes(n, 0x9e3779b97f4a7c15))
}
fn read(b: &DeviceBuffer, bytes: usize) -> Vec<u8> {
    let mut v = vec![0; bytes];
    copy_from_device_sync(&mut v, b.as_device_ptr()).unwrap();
    v
}
/// Best of `n` runs in milliseconds.
fn timed(s: &CudaStream, n: usize, mut f: impl FnMut()) -> f64 {
    (0..n)
        .map(|_| {
            s.synchronize().unwrap();
            let t = std::time::Instant::now();
            f();
            s.synchronize().unwrap();
            t.elapsed().as_secs_f64() * 1e3
        })
        .fold(f64::INFINITY, f64::min)
}

#[test]
fn muse_glimmer_packed_projections_match_reference_at_every_tile_width() {
    const WIDE: usize = 512;
    let _ctx = CudaContext::primary(&CudaDevice::get(0).unwrap()).unwrap();
    let stream = CudaStream::new().unwrap();
    let mg = MuseGlimmerKernels::load().unwrap();
    let reference = bare_cuda::qwen_kernels::QwenKernels::load().unwrap();
    let upload = |bytes: &[u8]| {
        let b = DeviceBuffer::alloc(bytes.len()).unwrap();
        copy_to_device_sync(b.as_device_ptr(), bytes).unwrap();
        b
    };
    for k in [6656usize, 4096, 19968] {
        let n = 64usize;
        let x = buffer(
            &(0..WIDE * k)
                .map(|i| ((i * 71 % 509) as f32 - 254.) / 32.)
                .collect::<Vec<_>>(),
        );
        let weights = upload(
            &(0..k * n / 2)
                .map(|i| (i * 137 + i / 31) as u8)
                .collect::<Vec<_>>(),
        );
        let scales = upload(
            &(0..k * n / 16)
                .map(|i| (1 + i * 29 % 126) as u8)
                .collect::<Vec<_>>(),
        );
        let global = upload(&0.125f32.to_le_bytes());
        let quant = DeviceBuffer::alloc(WIDE * k * 2).unwrap();
        let packed = DeviceBuffer::alloc(WIDE * k * 2).unwrap();
        let wide = DeviceBuffer::alloc(WIDE * k * 2).unwrap();
        let output = DeviceBuffer::alloc(WIDE * n * 2).unwrap();
        let expected = DeviceBuffer::alloc(WIDE * n * 2).unwrap();
        let w = weights.as_device_ptr();
        let sc = scales.as_device_ptr();
        let g = global.as_device_ptr();
        for rows in (1..=16).chain([32, 64, 128, 512]) {
            let len = rows * k as u32;
            mg.quantize(&stream, x.as_device_ptr(), quant.as_device_ptr(), len, 0.5)
                .unwrap();
            mg.pack_int(
                &stream,
                x.as_device_ptr(),
                packed.as_device_ptr(),
                k as u32,
                rows,
                0.5,
            )
            .unwrap();
            let mut plain = x.as_device_ptr();
            if rows >= 32 {
                plain = wide.as_device_ptr();
                mg.pack_wide(&stream, x.as_device_ptr(), plain, k as u32, rows)
                    .unwrap();
            }
            for (src, input, is_packed) in [
                (x.as_device_ptr(), plain, false),
                (quant.as_device_ptr(), packed.as_device_ptr(), true),
            ] {
                if !is_packed && matches!(rows, 9..=15) {
                    continue;
                }
                for start in (0..rows).step_by(8) {
                    reference
                        .linear_nvfp4_batched(
                            &stream,
                            src + u64::from(start) * k as u64 * 2,
                            w,
                            sc,
                            g,
                            rows.min(8) as i32,
                            k as i32,
                            n as i32,
                            expected.as_device_ptr() + u64::from(start) * n as u64 * 2,
                        )
                        .unwrap();
                }
                mg.projection(
                    &stream,
                    input,
                    w,
                    sc,
                    g,
                    k as i32,
                    n as i32,
                    output.as_device_ptr(),
                    rows,
                    is_packed,
                )
                .unwrap();
                stream.synchronize().unwrap();
                let mut want = vec![0; rows as usize * n * 2];
                let mut got = want.clone();
                copy_from_device_sync(&mut want, expected.as_device_ptr()).unwrap();
                copy_from_device_sync(&mut got, output.as_device_ptr()).unwrap();
                assert_eq!(got, want, "k={k}, rows={rows}, packed={is_packed}");
            }
        }
        // Reject unsupported dimensions rather than truncating the grid or indexing
        // a nonexistent specialization.
        for (width, outputs, rows) in [(6656, 15, 1), (6655, 16, 1), (6656, 16, 0), (6656, 16, 9)] {
            assert!(mg
                .projection(
                    &stream,
                    x.as_device_ptr(),
                    w,
                    sc,
                    g,
                    width,
                    outputs,
                    output.as_device_ptr(),
                    rows,
                    false
                )
                .is_err());
        }
        for (width, rows) in [(255, 1), (256, 32)] {
            assert!(mg
                .pack_int(
                    &stream,
                    x.as_device_ptr(),
                    packed.as_device_ptr(),
                    width,
                    rows,
                    0.5
                )
                .is_err());
        }
        assert!(mg
            .projection(
                &stream,
                packed.as_device_ptr(),
                w,
                sc,
                g,
                256,
                16,
                output.as_device_ptr(),
                32,
                true
            )
            .is_err());
    }
}

#[test]
fn muse_glimmer_wide_projection_preserves_fp32_order() {
    const ROWS: usize = 96;
    const N: usize = 16;
    let _ctx = CudaContext::primary(&CudaDevice::get(0).unwrap()).unwrap();
    let s = CudaStream::new().unwrap();
    let mg = MuseGlimmerKernels::load().unwrap();
    let global = buffer_u8(&1f32.to_le_bytes());
    let tiny = 2f32.powi(-30);
    // One stripe (no prefetch), both target widths and the long assistant input.
    for k in [512usize, 4096, 6656, 33280] {
        let mut x = noise(ROWS * k, 11, 3.);
        for v in x.iter_mut().step_by(16) {
            *v *= 2f32.powi(-12);
        }
        // Channel zero has unit weights. Cancel across quartets (index 2)
        // and within a quartet (index 8), in both orders. Adding tiny to 1
        // first loses it in FP32; cancelling first preserves it.
        for (i, (row, last)) in x.chunks_exact_mut(k).zip([2, 2, 8, 8]).enumerate() {
            row.fill(0.);
            row[0] = 1.;
            row[1] = -1.;
            row[last] = tiny;
            if i % 2 == 1 {
                row.swap(1, last);
            }
        }
        let x = buffer(&x);
        let mut w = random_bytes(k * N / 2, 12);
        let mut sc = random_bytes(k * N / 16, 14);
        for b in &mut sc {
            *b %= 127; // All finite unsigned E4M3 codes, including subnormals.
        }
        w[..k / 2].fill(0x22);
        sc[..k / 16].fill(0x38);
        let (w, sc) = (buffer_u8(&w), buffer_u8(&sc));
        let packed = DeviceBuffer::alloc(ROWS * k * 2).unwrap();
        let bytes = ROWS * N * 2;
        let want = buffer_u8(&vec![0xde; bytes]);
        let got = buffer_u8(&vec![0xff; bytes]);
        let project = |input, output, rows| {
            mg.projection(
                &s,
                input,
                w.as_device_ptr(),
                sc.as_device_ptr(),
                global.as_device_ptr(),
                k as i32,
                N as i32,
                output,
                rows,
                false,
            )
            .unwrap();
        };
        for row in (0..ROWS).step_by(8) {
            project(
                x.as_device_ptr() + (row * k * 2) as u64,
                want.as_device_ptr() + (row * N * 2) as u64,
                8,
            );
        }
        mg.pack_wide(
            &s,
            x.as_device_ptr(),
            packed.as_device_ptr(),
            k as u32,
            ROWS as u32,
        )
        .unwrap();
        project(packed.as_device_ptr(), got.as_device_ptr(), ROWS as u32);
        s.synchronize().unwrap();
        let (got, want) = (read(&got, bytes), read(&want, bytes));
        let pairs = got.as_chunks::<2>().0.iter().zip(want.as_chunks::<2>().0);
        for (i, (a, b)) in pairs.enumerate() {
            assert_eq!(a, b, "k={k} row={} col={}", i / N, i % N);
        }
        for (row, value) in [tiny, 0., tiny, 0.].into_iter().enumerate() {
            let at = row * N * 2;
            let bits = ((value.to_bits() >> 16) as u16).to_le_bytes();
            assert_eq!(&got[at..at + 2], &bits, "k={k} row={row}");
        }
    }
}

/// BF16 values spread over `[-scale, scale]`.
fn noise(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    random_bytes(n * 2, seed)
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| (i16::from_le_bytes(*b) as f32 / 32768.) * scale)
        .map(|x| f32::from_bits(x.to_bits() & 0xffff0000))
        .collect()
}
fn bf16s(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| f32::from_bits((u16::from_le_bytes(*b) as u32) << 16))
        .collect()
}
/// Root-mean-square difference relative to the reference.
fn relative_rms(a: &[f32], b: &[f32]) -> f64 {
    let sq = |x: f32| f64::from(x) * f64::from(x);
    let err: f64 = a.iter().zip(b).map(|(x, y)| sq(x - y)).sum();
    (err / b.iter().map(|&x| sq(x)).sum::<f64>()).sqrt()
}

/// The NVFP4 KV format on the host: E4M3 block scale, then E2M1 to nearest even.
fn fake_quantize(x: &[f32]) -> Vec<f32> {
    let e4m3 = |x: f32| {
        let e = x.log2().floor().max(-6.) as i32;
        let ulp = 2f32.powi(e - 3);
        ((x / ulp).round_ties_even() * ulp).min(448.)
    };
    const E2M1: [f32; 8] = [0., 0.5, 1., 1.5, 2., 3., 4., 6.];
    x.chunks(16)
        .flat_map(|block| {
            let max = block.iter().fold(0f32, |m, x| m.max(x.abs()));
            let scale = e4m3((max / 6.).max(1. / 512.));
            block.iter().map(move |&x| {
                let v = (x / scale).abs();
                let best = (0..8)
                    .min_by(|&a, &b| {
                        let d = |i: usize| (E2M1[i] - v).abs();
                        // Even encodings win ties.
                        d(a).total_cmp(&d(b)).then((a % 2).cmp(&(b % 2)))
                    })
                    .unwrap();
                E2M1[best].copysign(x) * scale
            })
        })
        .collect()
}

#[test]
fn muse_glimmer_grouped_attention_matches_reference() {
    const T: usize = 128;
    let _ctx = CudaContext::primary(&CudaDevice::get(0).unwrap()).unwrap();
    let s = CudaStream::new().unwrap();
    let mg = MuseGlimmerKernels::load().unwrap();
    let q = buffer(&noise(T * 4096, 1, 8.));
    let gate = buffer(&noise(T * 4096, 2, 4.));
    let want = DeviceBuffer::alloc(T * 4096 * 2).unwrap();
    let got = DeviceBuffer::alloc(T * 4096 * 2).unwrap();
    let partials = DeviceBuffer::alloc(MuseGlimmerKernels::partial_bytes(T, 8)).unwrap();
    // (position, ring capacity, window, rows)
    let causal = [
        (0, 4096, 0, 1),
        (0, 4096, 0, 128),
        (5, 4096, 0, 7),
        (31, 4096, 0, 33),
        (2048, 4096, 0, 8),
        (3968, 4096, 0, 128),
        (0, 2175, 2048, 128),
        (1, 2175, 2048, 15),
        (1984, 2175, 2048, 128),
        (2047, 2175, 2048, 2),
        (2100, 2175, 2048, 64),
        (2170, 2175, 2048, 16),
        (4301, 2175, 2048, 127),
        (6525, 2175, 2048, 1),
    ];
    for nvfp4 in [false, true] {
        let cap = 4096;
        let (k, v) = (noise(cap * 256, 3, 3.), noise(cap * 256, 4, 2.));
        let (bk, bv) = if nvfp4 {
            (buffer(&fake_quantize(&k)), buffer(&fake_quantize(&v)))
        } else {
            (buffer(&k), buffer(&v))
        };
        for (pos, capacity, window, rows) in causal {
            let (mut keys, mut values) = (bk.as_device_ptr(), bv.as_device_ptr());
            mg.attention(
                &s,
                q.as_device_ptr(),
                keys,
                values,
                gate.as_device_ptr(),
                want.as_device_ptr(),
                pos,
                capacity,
                window,
                rows,
            )
            .unwrap();
            let format = if nvfp4 {
                KvFormat::Nvfp4
            } else {
                KvFormat::Bf16
            };
            let bytes = format.plane_bytes(capacity as usize);
            let planes = [(&k, &keys), (&v, &values)].map(|(x, _)| {
                let plane = DeviceBuffer::alloc(bytes).unwrap();
                if nvfp4 {
                    let x = buffer(&x[..capacity as usize * 256]);
                    // Start mid-ring so that the packer wraps.
                    let ring = DeviceBuffer::alloc(capacity as usize * 512).unwrap();
                    let start = 100usize;
                    let head = (capacity as usize - start) * 512;
                    for (dst, src, n) in [(0, start * 512, head), (head, 0, start * 512)] {
                        bare_cuda::copy_device_async(
                            ring.as_device_ptr() + dst as u64,
                            x.as_device_ptr() + src as u64,
                            n,
                            &s,
                        )
                        .unwrap();
                    }
                    mg.pack_kv(
                        &s,
                        ring.as_device_ptr(),
                        plane.as_device_ptr(),
                        0,
                        start as u32,
                        capacity,
                        capacity,
                    )
                    .unwrap();
                    s.synchronize().unwrap();
                }
                plane
            });
            if nvfp4 {
                keys = planes[0].as_device_ptr();
                values = planes[1].as_device_ptr();
            }
            let a = Attention {
                q: q.as_device_ptr(),
                keys,
                values,
                gate: gate.as_device_ptr(),
                out: got.as_device_ptr(),
                partials: partials.as_device_ptr(),
                step: 0,
                pos: pos as i32,
                capacity: capacity as i32,
                window: window as i32,
            };
            let len = rows as usize * 4096 * 2;
            for split in [false, true] {
                mg.gqa_attention(&s, &a, format, rows, split).unwrap();
                s.synchronize().unwrap();
                assert!(
                    read(&got, len) == read(&want, len),
                    "pos={pos} rows={rows} split={split} nvfp4={nvfp4}"
                );
            }
            for splits in [1, 3, 6] {
                mg.flash_attention(&s, &a, format, rows, splits).unwrap();
                s.synchronize().unwrap();
                let err = relative_rms(&bf16s(&read(&got, len)), &bf16s(&read(&want, len)));
                // BF16 output rounding alone is 2^-9 relative at worst.
                assert!(err < 1.5e-3, "flash error {err} at pos={pos} rows={rows}");
            }
        }
    }
}

#[test]
fn muse_glimmer_fast_projections_stay_within_bf16_rounding() {
    const T: usize = 300;
    let _ctx = CudaContext::primary(&CudaDevice::get(0).unwrap()).unwrap();
    let s = CudaStream::new().unwrap();
    let mg = MuseGlimmerKernels::load().unwrap();
    for (k, n) in [(6656usize, 256usize), (19968, 128), (33280, 64)] {
        let x = buffer(&noise(T * k, 11, 3.));
        let w: Vec<_> = (0..2)
            .map(|i| buffer_u8(&random_bytes(k * n / 2, 12 + i)))
            .collect();
        // Block scales between 2^-4 and 2^3, including E4M3 subnormals.
        let sc: Vec<_> = (0..2)
            .map(|i| {
                buffer_u8(
                    &random_bytes(k * n / 16, 14 + i)
                        .iter()
                        .map(|b| if b % 64 == 0 { 3 } else { 24 + b % 56 })
                        .collect::<Vec<_>>(),
                )
            })
            .collect();
        let global = buffer_u8(&0.003f32.to_le_bytes());
        let sized = || DeviceBuffer::alloc(T * k * 2).unwrap();
        let (packed, tmp) = (sized(), sized());
        let out = |i: usize| DeviceBuffer::alloc((T + i) * n * 2).unwrap();
        let (want, gate, up, got) = (out(0), out(0), out(0), [out(0), out(0)]);
        let matrix = |i: usize| FastProjection {
            weights: w[i].as_device_ptr(),
            scales: sc[i].as_device_ptr(),
            global: global.as_device_ptr(),
            out: got[i].as_device_ptr(),
        };
        let exact = |i: usize, dst: &DeviceBuffer, input: bool| {
            for row in (0..T).step_by(8) {
                let rows = (T - row).min(8) as u32;
                let mut src = x.as_device_ptr() + (row * k * 2) as u64;
                if input {
                    mg.pack_int(&s, src, tmp.as_device_ptr(), k as u32, rows, 0.5)
                        .unwrap();
                    src = tmp.as_device_ptr();
                }
                mg.projection(
                    &s,
                    src,
                    w[i].as_device_ptr(),
                    sc[i].as_device_ptr(),
                    global.as_device_ptr(),
                    k as i32,
                    n as i32,
                    dst.as_device_ptr() + (row * n * 2) as u64,
                    rows,
                    input,
                )
                .unwrap();
            }
        };
        let len = T * n * 2;
        for rows in [1usize, 127, 128, T] {
            mg.fast_projections(
                &s,
                x.as_device_ptr(),
                &[(matrix(0), n as u32), (matrix(1), n as u32)],
                k as u32,
                rows as u32,
                0,
            )
            .unwrap();
            for (i, got) in got.iter().enumerate() {
                exact(i, &want, false);
                s.synchronize().unwrap();
                let len = rows * n * 2;
                let err = relative_rms(&bf16s(&read(got, len)), &bf16s(&read(&want, len)));
                println!("BF16 k={k} rows={rows} matrix={i}: {err:.2e}");
                assert!(err < 1e-3, "BF16 k={k} rows={rows}: {err}");
            }
        }
        if k == 33280 {
            continue;
        }
        mg.pack_nvfp4(
            &s,
            x.as_device_ptr(),
            packed.as_device_ptr(),
            k as u32,
            T as u32,
            0.5,
        )
        .unwrap();
        for fused in [false, true] {
            mg.fast_mlp(
                &s,
                packed.as_device_ptr(),
                matrix(0),
                fused.then(|| matrix(1)),
                k as u32,
                n as u32,
                T as u32,
            )
            .unwrap();
            exact(0, &gate, true);
            exact(1, &up, true);
            s.synchronize().unwrap();
            let mut want = bf16s(&read(&gate, len));
            if fused {
                for (g, u) in want.iter_mut().zip(bf16s(&read(&up, len))) {
                    *g = *g / (1. + (-*g).exp()) * u;
                }
            }
            let err = relative_rms(&bf16s(&read(&got[0], len)), &want);
            println!("MLP k={k} fused={fused}: {err:.2e}");
            assert!(err < 4e-3, "MLP k={k} fused={fused}: {err}");
        }
    }
}

/// The exact MLP takes block products from the FP4 MMA. Extreme operands and
/// scales must still give the bits of the integer kernels' fused multiply-add.
#[test]
fn muse_glimmer_wide_mlp_is_exact_for_extreme_blocks() {
    const T: usize = 96;
    let (k, n) = (6656usize, 64usize);
    let _ctx = CudaContext::primary(&CudaDevice::get(0).unwrap()).unwrap();
    let s = CudaStream::new().unwrap();
    let mg = MuseGlimmerKernels::load().unwrap();
    // Random BF16 bit patterns: magnitudes from 2^-20 to 2^20, many per block.
    let x: Vec<f32> = random_bytes(T * k * 4, 31)
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| {
            let bits = u32::from_le_bytes(*b);
            f32::from_bits((bits & 0x807f0000) | ((107 + (bits & 0xffff) % 41) << 23))
        })
        .collect();
    let x = buffer(&x);
    // Mostly +-6 weights, then arbitrary ones, with every finite E4M3 scale.
    let mut w = random_bytes(k * n / 2, 32);
    for b in &mut w[..k * n / 4] {
        *b = (*b & 0x88) | 0x77;
    }
    let sc: Vec<u8> = random_bytes(k * n / 16, 33)
        .iter()
        .map(|b| b % 127)
        .collect();
    let (w, sc) = (buffer_u8(&w), buffer_u8(&sc));
    let g = buffer_u8(&1e-9f32.to_le_bytes());
    let packed = DeviceBuffer::alloc(T * k * 2).unwrap();
    let (want, got) = (
        DeviceBuffer::alloc(T * n * 2).unwrap(),
        DeviceBuffer::alloc(T * n * 2).unwrap(),
    );
    for global in [1e-3f32, 0.5, 100.] {
        let run = |first: usize, rows: usize, dst: &DeviceBuffer| {
            let at = |p: u64, width: usize| p + (first * width * 2) as u64;
            let src = at(x.as_device_ptr(), k);
            mg.pack_int(
                &s,
                src,
                packed.as_device_ptr(),
                k as u32,
                rows as u32,
                global,
            )
            .unwrap();
            mg.projection(
                &s,
                packed.as_device_ptr(),
                w.as_device_ptr(),
                sc.as_device_ptr(),
                g.as_device_ptr(),
                k as i32,
                n as i32,
                at(dst.as_device_ptr(), n),
                rows as u32,
                true,
            )
            .unwrap();
        };
        for row in (0..T).step_by(8) {
            run(row, 8, &want);
        }
        run(0, T, &got);
        s.synchronize().unwrap();
        let want = read(&want, T * n * 2);
        assert!(bf16s(&want).iter().any(|&v| v != 0.));
        assert!(read(&got, T * n * 2) == want, "global={global}");
    }
}

/// Real layer shapes, for kernel timing: `-- --ignored --nocapture kbench`.
#[test]
#[ignore = "timing only"]
fn muse_glimmer_kbench_projections() {
    let _ctx = CudaContext::primary(&CudaDevice::get(0).unwrap()).unwrap();
    let s = CudaStream::new().unwrap();
    let mg = MuseGlimmerKernels::load().unwrap();
    const T: usize = 512;
    let weights = random(6656 * 19968 / 2);
    let scales = buffer_u8(&vec![0x38; 6656 * 19968 / 16]);
    let global = buffer_u8(&0.125f32.to_le_bytes());
    let x = buffer(&vec![1.; T * 19968]);
    let packed = DeviceBuffer::alloc(T * 19968 * 2).unwrap();
    let y = DeviceBuffer::alloc(T * 19968 * 2).unwrap();
    for (k, n, input) in [
        (6656usize, 4096usize, false),
        (4096, 6656, false),
        (6656, 19968, true),
        (19968, 6656, true),
    ] {
        for rows in [16u32, 32, 128, 512] {
            let mut src = x.as_device_ptr();
            if input {
                mg.pack_int(&s, src, packed.as_device_ptr(), k as u32, rows, 0.5)
                    .unwrap();
                src = packed.as_device_ptr();
            } else if rows >= 32 {
                mg.pack_wide(&s, src, packed.as_device_ptr(), k as u32, rows)
                    .unwrap();
                src = packed.as_device_ptr();
            }
            let reps = 2048 / rows;
            let ms = timed(&s, 3, || {
                for _ in 0..reps {
                    mg.projection(
                        &s,
                        src,
                        weights.as_device_ptr(),
                        scales.as_device_ptr(),
                        global.as_device_ptr(),
                        k as i32,
                        n as i32,
                        y.as_device_ptr(),
                        rows,
                        input,
                    )
                    .unwrap();
                }
            });
            let gmac = (2048 * k * n) as f64 / ms / 1e6;
            println!("k={k} n={n} mlp={input} rows={rows}: {ms:.2} ms/2K tokens, {gmac:.0} GMAC/s");
        }
    }
}

/// FAST decode kernels: near the exact result, and every row has the same bits
/// whatever else is in its tile. `plain == dflash2` rests on the latter.
#[test]
fn muse_glimmer_fast_steps_are_row_independent() {
    let _ctx = CudaContext::primary(&CudaDevice::get(0).unwrap()).unwrap();
    let s = CudaStream::new().unwrap();
    let mg = MuseGlimmerKernels::load().unwrap();
    const N: usize = 256;
    for k in [6656usize, 4096, 19968] {
        let x = buffer(&noise(16 * k, 21, 3.));
        // Two siblings, then the rows a shortlist skips.
        let w = buffer_u8(&random_bytes(k * 3 * N / 2, 22));
        let sc = random_bytes(k * 3 * N / 16, 23);
        let sc = sc.iter().map(|b| if b % 64 == 0 { 3 } else { 24 + b % 56 });
        let sc = buffer_u8(&sc.collect::<Vec<_>>());
        let g = buffer_u8(&0.003f32.to_le_bytes());
        let alloc = |n: usize| DeviceBuffer::alloc(n).unwrap();
        let outs = [(); 4].map(|()| alloc(16 * N * 2));
        let [a, b, want_a, want_b] = outs.each_ref().map(|o| o.as_device_ptr());
        // Ends inside a 64-channel block, and skips rows inside another.
        let (n, split) = (N as i32, N as i32 + 40);
        let m = Segments {
            w: w.as_device_ptr(),
            sc: sc.as_device_ptr(),
            out: [a, b, 0, 0],
            g: [0.003, 0.003, 0., 0.],
            end: [n, 2 * n - 24, 0, 0],
            split,
            gap: n,
        };
        let exact = Segments {
            out: [want_a, want_b, 0, 0],
            ..m
        };
        let (kk, xp) = (k as i32, x.as_device_ptr());
        mg.fused(&s, xp, exact, kk, 16).unwrap();
        mg.step_fused(&s, xp, m, kk, 16).unwrap();
        s.synchronize().unwrap();
        let widths = [N * 2, (N - 24) * 2];
        let full = [0, 1].map(|i| read(&outs[i], 16 * widths[i]));
        for i in 0..2 {
            let want = read(&outs[2 + i], 16 * widths[i]);
            let err = relative_rms(&bf16s(&full[i]), &bf16s(&want));
            println!("step k={k} segment={i}: {err:.2e}");
            assert!(err < 1e-3, "k={k}: {err}");
        }
        for (first, rows) in [(0, 1), (5, 1), (3, 7), (2, 9)]
            .into_iter()
            .chain((1..=16).map(|rows| (16 - rows as usize, rows)))
        {
            let src = xp + (first * k * 2) as u64;
            mg.step_fused(&s, src, m, kk, rows).unwrap();
            s.synchronize().unwrap();
            for i in 0..2 {
                let len = rows as usize * widths[i];
                assert!(
                    read(&outs[i], len) == full[i][first * widths[i]..][..len],
                    "k={k} first={first} rows={rows}"
                );
            }
        }
        // The MLP kernels, on the rows' own packed activations.
        let packed = alloc(16 * k * 2);
        let matrix = |i: usize, out: u64| FastProjection {
            weights: w.as_device_ptr() + (i * N * k / 2) as u64,
            scales: sc.as_device_ptr() + (i * N * k / 16) as u64,
            global: g.as_device_ptr(),
            out,
        };
        if k == 4096 {
            continue;
        }
        for fused in [false, true] {
            let run = |first: usize, rows: u32| {
                let (src, pp) = (xp + (first * k * 2) as u64, packed.as_device_ptr());
                mg.pack_nvfp4(&s, src, pp, k as u32, rows, 0.5).unwrap();
                let up = fused.then(|| matrix(1, 0));
                mg.fast_mlp(&s, pp, matrix(0, a), up, k as u32, N as u32, rows)
                    .unwrap();
                s.synchronize().unwrap();
                read(&outs[0], rows as usize * N * 2)
            };
            let full = run(0, 16);
            for (first, rows) in [(0, 1), (9, 1), (4, 5), (1, 15)] {
                assert!(
                    run(first, rows) == full[first * N * 2..][..rows as usize * N * 2],
                    "MLP k={k} fused={fused} first={first} rows={rows}"
                );
            }
            let pp = packed.as_device_ptr();
            mg.pack_int(&s, xp, pp, k as u32, 16, 0.5).unwrap();
            for (i, dst) in [want_a, want_b].into_iter().enumerate() {
                let f = matrix(i, dst);
                let n = N as i32;
                mg.projection(
                    &s, pp, f.weights, f.scales, f.global, kk, n, dst, 16, true,
                )
                .unwrap();
            }
            s.synchronize().unwrap();
            let mut want = bf16s(&read(&outs[2], 16 * N * 2));
            if fused {
                for (g, u) in want.iter_mut().zip(bf16s(&read(&outs[3], 16 * N * 2))) {
                    *g = *g / (1. + (-*g).exp()) * u;
                }
            }
            let err = relative_rms(&bf16s(&full), &want);
            println!("step MLP k={k} fused={fused}: {err:.2e}");
            assert!(err < 4e-3, "MLP k={k} fused={fused}: {err}");
        }
    }
}

/// Decode tiles at real layer shapes: `-- --ignored --nocapture kbench_step`.
#[test]
#[ignore = "timing only"]
fn muse_glimmer_kbench_step() {
    const LAYERS: u64 = 8; // More weights than any cache holds.
    let _ctx = CudaContext::primary(&CudaDevice::get(0).unwrap()).unwrap();
    let s = CudaStream::new().unwrap();
    let mg = MuseGlimmerKernels::load().unwrap();
    let elements = 6656 * 19968u64;
    let weights = random((LAYERS * elements / 2) as usize);
    let scales = buffer_u8(&vec![0x38; (LAYERS * elements / 16) as usize]);
    let g = buffer_u8(&0.125f32.to_le_bytes());
    let x = buffer(&vec![1.; 16 * 33280]);
    let y = DeviceBuffer::alloc(16 * 19968 * 2).unwrap();
    let packed = DeviceBuffer::alloc(16 * 19968 * 2).unwrap();
    let (xp, yp, pp) = (x.as_device_ptr(), y.as_device_ptr(), packed.as_device_ptr());
    let at = |i: u64, n: u64, k: u64| {
        (
            weights.as_device_ptr() + i * n * k / 2,
            scales.as_device_ptr() + i * n * k / 16,
        )
    };
    let report = |name: &str, rows: u32, n: u64, k: u64, f: &mut dyn FnMut(u64)| {
        let count = LAYERS * elements / (n * k);
        let ms = timed(&s, 5, || (0..count).for_each(&mut *f));
        let gbs = (count * n * k * 9 / 16) as f64 / ms / 1e6;
        println!("{name:9} n={n} k={k} rows={rows}: {gbs:.0} GB/s of weights");
    };
    for rows in [1u32, 16] {
        for (n, k) in [(8704u64, 6656u64), (6656, 4096), (19968, 6656)] {
            let segments = |i| {
                let (w, sc) = at(i, n, k);
                Segments {
                    w,
                    sc,
                    out: [yp, 0, 0, 0],
                    g: [1.; 4],
                    end: [n as i32, 0, 0, 0],
                    split: i32::MAX,
                    gap: 0,
                }
            };
            report("exact", rows, n, k, &mut |i| {
                mg.fused(&s, xp, segments(i), k as i32, rows).unwrap()
            });
            report("fast", rows, n, k, &mut |i| {
                mg.step_fused(&s, xp, segments(i), k as i32, rows).unwrap()
            });
        }
        for (n, k, fused) in [(2 * 19968u64, 6656u64, true), (6656, 19968, false)] {
            let gp = g.as_device_ptr();
            let m = |i, half: u64| {
                let (w, sc) = at(i, n, k);
                let side = half * n / 2 * k;
                FastProjection {
                    weights: w + side / 2,
                    scales: sc + side / 16,
                    global: gp,
                    out: yp,
                }
            };
            mg.pack_int(&s, xp, pp, k as u32, rows, 0.5).unwrap();
            report("exact MLP", rows, n, k, &mut |i| {
                let (a, b) = (m(i, 0), m(i, 1));
                if fused {
                    let gate_up = GateUp {
                        x: [pp; 2],
                        w: [a.weights, b.weights],
                        sc: [a.scales, b.scales],
                        g: [0.125; 2],
                        k: k as i32,
                        n: n as i32 / 2,
                        out: yp,
                    };
                    return mg.gate_up(&s, gate_up, rows).unwrap();
                }
                let (n, k) = (n as i32, k as i32);
                mg.projection(&s, pp, a.weights, a.scales, gp, k, n, yp, rows, true)
                    .unwrap()
            });
            mg.pack_nvfp4(&s, xp, pp, k as u32, rows, 0.5).unwrap();
            report("fast MLP", rows, n, k, &mut |i| {
                let channels = if fused { n / 2 } else { n } as u32;
                let up = fused.then(|| m(i, 1));
                mg.fast_mlp(&s, pp, m(i, 0), up, k as u32, channels, rows)
                    .unwrap()
            });
        }
    }
}

/// Repeats 8 MiB of random bytes with a period that is coprime to every row size.
fn wide_buffer(len: usize, seed: u64, map: impl Fn(u8) -> u8) -> DeviceBuffer {
    let block: Vec<u8> = random_bytes((8 << 20) - 1, seed)
        .into_iter()
        .map(map)
        .collect();
    let b = DeviceBuffer::alloc(len).unwrap();
    for at in (0..len).step_by(block.len()) {
        let n = block.len().min(len - at);
        copy_to_device_sync(b.as_device_ptr() + at as u64, &block[..n]).unwrap();
    }
    b
}

const VERIFY_ROWS: [usize; 13] = [1, 8, 16, 17, 24, 31, 32, 33, 47, 48, 49, 63, 64];

/// `run(first, rows)` returns the output planes of rows `first..first + rows`, each with 64
/// rows of the given byte width that hold 0xaa where nothing was written.
fn check_verify_widths(
    name: &str,
    widths: &[usize],
    reference: impl Fn(usize, usize) -> Vec<Vec<u8>>,
    wide: impl Fn(usize, usize) -> Vec<Vec<u8>>,
) {
    // Every row alone, with the 16-row kernel that plain decode uses.
    let mut want: Vec<_> = widths.iter().map(|w| Vec::with_capacity(64 * w)).collect();
    for r in 0..64 {
        for ((want, got), w) in want.iter_mut().zip(reference(r, 1)).zip(widths) {
            want.extend_from_slice(&got[..*w]);
        }
    }
    let check = |label: &str, first: usize, rows: usize, got: Vec<Vec<u8>>| {
        for (i, ((want, got), w)) in want.iter().zip(&got).zip(widths).enumerate() {
            let want = &want[first * w..][..rows * w];
            let diff = want.iter().zip(got).filter(|(a, b)| a != b).count();
            assert_eq!(
                diff, 0,
                "{name} {label} segment={i} first={first} rows={rows}"
            );
            assert!(
                got[rows * w..].iter().all(|b| *b == 0xaa),
                "{name} {label} segment={i} rows={rows} wrote past its rows"
            );
        }
    };
    for plane in &want {
        let values = bf16s(plane);
        assert!(values.iter().all(|v| v.is_finite()), "{name}");
        assert!(
            values.iter().filter(|v| **v != 0.).count() > values.len() / 2,
            "{name}"
        );
    }
    for first in [0, 16, 32, 48] {
        check("step", first, 16, reference(first, 16));
    }
    for rows in VERIFY_ROWS {
        check("wide", 0, rows, wide(0, rows));
    }
    // The same rows in other places of a tile.
    for (first, rows) in [(5, 17), (13, 40), (15, 49)] {
        check("wide", first, rows, wide(first, rows));
    }
    println!("{name}: 0 bytes differ at rows {VERIFY_ROWS:?}");
}

/// One weight pass over 17..=64 rows gives every row the bits of the 16-row kernels.
#[test]
fn muse_glimmer_verify_projections_match_step_at_every_width() {
    const V: usize = 202048;
    let _ctx = CudaContext::primary(&CudaDevice::get(0).unwrap()).unwrap();
    let s = CudaStream::new().unwrap();
    let mg = MuseGlimmerKernels::load().unwrap();
    let w = wide_buffer(6656 * V / 2, 31, |b| b);
    let sc = wide_buffer(
        6656 * V / 16,
        32,
        |b| if b % 64 == 0 { 3 } else { 24 + b % 56 },
    );
    let x = buffer(&noise(64 * 6656, 33, 3.));
    let out = DeviceBuffer::alloc(64 * V * 2).unwrap();
    let blank = vec![0xaa; 64 * V * 2];
    let shortlist = 131072;
    let skipped = V - shortlist;
    // Ends inside a warp's channels, and skips rows inside another's.
    let cases: [(&str, usize, &[usize], usize, usize); 5] = [
        ("qkvg", 6656, &[4096, 256, 256, 4096], usize::MAX, 0),
        ("o_proj", 4096, &[6656], usize::MAX, 0),
        ("head", 6656, &[V], usize::MAX, 0),
        (
            "head shortlist",
            6656,
            &[shortlist],
            200000 - skipped,
            skipped,
        ),
        ("odd split", 256, &[232, 368], 296, 4096),
    ];
    for (name, k, outputs, split, gap) in cases {
        let mut m = Segments {
            w: w.as_device_ptr(),
            sc: sc.as_device_ptr(),
            out: [0; 4],
            g: [0.003, 0.004, 0.005, 0.006],
            end: [0; 4],
            split: split.min(i32::MAX as usize) as i32,
            gap: gap as i32,
        };
        let (mut end, mut at) = (0, out.as_device_ptr());
        for (i, n) in outputs.iter().enumerate() {
            end += n;
            m.end[i] = end as i32;
            m.out[i] = at;
            at += (64 * n * 2) as u64;
        }
        let widths: Vec<_> = outputs.iter().map(|n| n * 2).collect();
        let run = |first: usize, rows: usize, wide: bool| {
            copy_to_device_sync(out.as_device_ptr(), &blank[..64 * end * 2]).unwrap();
            let (src, k) = (x.as_device_ptr() + (first * k * 2) as u64, k as i32);
            if wide {
                mg.wide_step_fused(&s, src, m, k, rows as u32).unwrap();
            } else {
                mg.step_fused(&s, src, m, k, rows as u32).unwrap();
            }
            s.synchronize().unwrap();
            let mut planes = read(&out, 64 * end * 2);
            let mut split = Vec::new();
            for w in &widths {
                let rest = planes.split_off(64 * w);
                split.push(std::mem::replace(&mut planes, rest));
            }
            split
        };
        check_verify_widths(
            name,
            &widths,
            |f, r| run(f, r, false),
            |f, r| run(f, r, true),
        );
        if name == "qkvg" {
            // The tensor map is part of the captured arguments.
            let want = run(0, 48, true);
            copy_to_device_sync(out.as_device_ptr(), &blank[..64 * end * 2]).unwrap();
            let graph = bare_cuda::CudaGraphExec::capture(&s, || {
                mg.wide_step_fused(&s, x.as_device_ptr(), m, k as i32, 48)
            })
            .unwrap();
            graph.launch(&s).unwrap();
            s.synchronize().unwrap();
            assert!(read(&out, 64 * end * 2) == want.concat(), "graph replay");
        }
    }
}

#[test]
fn muse_glimmer_verify_mlp_matches_step_at_every_width() {
    let _ctx = CudaContext::primary(&CudaDevice::get(0).unwrap()).unwrap();
    let s = CudaStream::new().unwrap();
    let mg = MuseGlimmerKernels::load().unwrap();
    let elements = 6656 * 19968;
    let w = wide_buffer(elements, 41, |b| b);
    let sc = wide_buffer(
        elements / 8,
        42,
        |b| if b % 64 == 0 { 3 } else { 24 + b % 56 },
    );
    let g = buffer_u8(&0.003f32.to_le_bytes());
    let x = buffer(&noise(64 * 19968, 43, 3.));
    let packed = DeviceBuffer::alloc(64 * 19968).unwrap();
    let out = DeviceBuffer::alloc(64 * 19968 * 2).unwrap();
    let matrix = |i: usize| FastProjection {
        weights: w.as_device_ptr() + (i * elements / 2) as u64,
        scales: sc.as_device_ptr() + (i * elements / 16) as u64,
        global: g.as_device_ptr(),
        out: out.as_device_ptr(),
    };
    for (name, k, n) in [("gate_up", 6656usize, 19968usize), ("down", 19968, 6656)] {
        let blank = vec![0xaa; 64 * n * 2];
        let run = |first: usize, rows: usize, wide: bool| {
            copy_to_device_sync(out.as_device_ptr(), &blank).unwrap();
            let src = x.as_device_ptr() + (first * k * 2) as u64;
            let pp = packed.as_device_ptr();
            let (k, n, rows) = (k as u32, n as u32, rows as u32);
            mg.pack_nvfp4(&s, src, pp, k, rows, 0.5).unwrap();
            let up = (name == "gate_up").then(|| matrix(1));
            if wide {
                mg.wide_step_mlp(&s, pp, matrix(0), up, k, n, rows).unwrap();
            } else {
                mg.fast_mlp(&s, pp, matrix(0), up, k, n, rows).unwrap();
            }
            s.synchronize().unwrap();
            vec![read(&out, blank.len())]
        };
        check_verify_widths(
            name,
            &[n * 2],
            |f, r| run(f, r, false),
            |f, r| run(f, r, true),
        );
    }
}

#[test]
fn muse_glimmer_striped_wide_matches_canonical_at_target_input_widths() {
    // Keep the 13/39-stripe K loops, with several physical channel groups
    // but fewer outputs than the full matrices.
    const N: usize = 512;
    let _ctx = CudaContext::primary(&CudaDevice::get(0).unwrap()).unwrap();
    let s = CudaStream::new().unwrap();
    let mg = MuseGlimmerKernels::load().unwrap();
    let g = buffer_u8(&0.003f32.to_le_bytes());
    let out = DeviceBuffer::alloc(512 * N * 2).unwrap();
    let y = out.as_device_ptr();
    for (k, index) in [(6656usize, 0), (19968, 2)] {
        let size = k * N;
        let x = buffer(&noise(512 * k, 91, 3.));
        let packed = DeviceBuffer::alloc(512 * k * 2).unwrap();
        let tmp = DeviceBuffer::alloc(size / 4).unwrap();
        let pp = packed.as_device_ptr();
        let (k, n) = (k as u32, N as u32);
        let gate = index == 0;
        let (h, i) = if gate { (k, n) } else { (n, k) };
        for layout in [MlpLayout::Six, MlpLayout::Striped] {
            let w = random(3 * size / 2);
            let mut scales = random_bytes(3 * size / 16, 33);
            for v in &mut scales {
                *v = if layout == MlpLayout::Six {
                    64 + *v % 63
                } else {
                    *v % 127
                };
            }
            let sc = buffer_u8(&scales);
            let matrices = std::array::from_fn(|j| FastProjection {
                weights: w.as_device_ptr() + (j * size / 2) as u64,
                scales: sc.as_device_ptr() + (j * size / 16) as u64,
                global: g.as_device_ptr(),
                out: y,
            });
            let m = matrices[index];
            mg.pack_int(&s, x.as_device_ptr(), pp, k, 512, 0.5).unwrap();
            mg.projection(
                &s, pp, m.weights, m.scales, m.global, k as i32, n as i32, y, 512, true,
            )
            .unwrap();
            s.synchronize().unwrap();
            let want = read(&out, 512 * N * 2);
            assert_eq!(
                mg.prepare_mlp(&s, matrices, h, i, tmp.as_device_ptr(), size / 4)
                    .unwrap(),
                [layout; 2]
            );
            s.synchronize().unwrap();
            for rows in [32, 64, 96, 512] {
                copy_to_device_sync(y, &vec![0xff; want.len()]).unwrap();
                mg.striped_wide(&s, pp, m, k, n, rows, layout, gate).unwrap();
                s.synchronize().unwrap();
                let got = read(&out, want.len());
                let len = rows as usize * N * 2;
                assert!(got[..len] == want[..len], "{layout:?} k={k} rows={rows}");
                assert!(got[len..].iter().all(|&b| b == 0xff), "overwrote tail");
            }
        }
    }
}

#[test]
fn muse_glimmer_striped_mlp_matches_canonical_bytes() {
    use MlpLayout::*;
    const H: usize = 512;
    // Exercise repeated pipeline wraps and the final partial wide K tile.
    const I: usize = 6656;
    const SIZE: usize = H * I;
    let _ctx = CudaContext::primary(&CudaDevice::get(0).unwrap()).unwrap();
    let s = CudaStream::new().unwrap();
    let mg = MuseGlimmerKernels::load().unwrap();
    let w = buffer_u8(&random_bytes(3 * SIZE / 2, 15));
    let g = buffer_u8(&0.003f32.to_le_bytes());
    let x = buffer(&noise(129 * I, 42, 3.));
    let quant = DeviceBuffer::alloc(129 * I * 2).unwrap();
    let tmp = DeviceBuffer::alloc(SIZE / 4).unwrap();
    let out = DeviceBuffer::alloc(129 * I * 2).unwrap();
    let pp = quant.as_device_ptr();
    let y = out.as_device_ptr();
    for (exception, expected) in [
        (None, [Six, Six]),
        (Some(63), [Striped, Six]),
        (Some(0), [Six, Striped]),
        (Some(0xb8), [Canonical; 2]),
        (Some(127), [Canonical; 2]),
    ] {
        let mut scales: Vec<_> = random_bytes(3 * SIZE / 16, 33)
            .iter()
            .map(|b| 64 + b % 63)
            .collect();
        if let Some(code) = exception {
            let last = if code == 63 { 2 } else { 3 };
            scales[last * SIZE / 16 - 1] = code;
        }
        let sc = buffer_u8(&scales);
        let packed_w = buffer_u8(&read(&w, 3 * SIZE / 2));
        let packed_sc = buffer_u8(&scales);
        let matrices = |w: &DeviceBuffer, sc: &DeviceBuffer| {
            std::array::from_fn::<_, 3, _>(|i| FastProjection {
                weights: w.as_device_ptr() + (i * SIZE / 2) as u64,
                scales: sc.as_device_ptr() + (i * SIZE / 16) as u64,
                global: g.as_device_ptr(),
                out: y,
            })
        };
        let plain = matrices(&w, &sc);
        let packed = matrices(&packed_w, &packed_sc);
        let prepare = |bytes| {
            mg.prepare_mlp(&s, packed, H as u32, I as u32, tmp.as_device_ptr(), bytes)
                .unwrap()
        };
        assert_eq!(prepare(SIZE / 4 - 1), [Canonical; 2]);
        assert_eq!(
            mg.prepare_mlp(&s, packed, 256, I as u32, tmp.as_device_ptr(), SIZE / 4)
                .unwrap(),
            [Canonical; 2]
        );
        assert_eq!(
            mg.prepare_mlp(
                &s,
                packed,
                H as u32,
                I as u32,
                tmp.as_device_ptr() + 1,
                SIZE / 4
            )
            .unwrap(),
            [Canonical; 2]
        );
        assert_eq!(prepare(SIZE / 4), expected);
        s.synchronize().unwrap();
        // Check the physical bytes independently of either CUDA reader.
        let encoded = read(&packed_sc, scales.len());
        if expected == [Canonical; 2] {
            assert!(encoded == scales);
            assert!(read(&packed_w, 3 * SIZE / 2) == read(&w, 3 * SIZE / 2));
            continue;
        }
        for m in 0..3 {
            let (group, stripes) = if m == 2 {
                (128, I / 256)
            } else {
                (64, H / 256)
            };
            let start = m * SIZE / 16;
            for (j, &want) in scales[start..start + SIZE / 16].iter().enumerate() {
                let row = j / 16 / stripes;
                let stripe = j / 16 % stripes;
                let base = (row / group * stripes + stripe) * group;
                let got = if expected[m / 2] == Six {
                    let plane = |p: usize| {
                        encoded[start + base * 12 + (p * group + row % group) * 4 + j % 4]
                    };
                    64 + if j % 16 < 12 {
                        plane(j % 16 / 4) & 63
                    } else {
                        (plane(0) >> 6) | ((plane(1) >> 6) << 2) | ((plane(2) >> 6) << 4)
                    }
                } else {
                    encoded[start + (base + row % group) * 16 + j % 16]
                };
                assert_eq!(got, want, "matrix={m} scale={j}");
            }
        }
        for (index, k, n) in [(0, H as u32, I as u32), (2, I as u32, H as u32)] {
            let layout = expected[index / 2];
            let fused = index == 0;
            let result = |rows: u32| {
                s.synchronize().unwrap();
                let bytes = read(&out, (rows * n * 2) as usize);
                copy_to_device_sync(y, &vec![0xaa; bytes.len()]).unwrap();
                bytes
            };
            for rows in (1..=16).chain([17, 32, 33, 48, 49, 64, 65, 129]) {
                mg.pack_nvfp4(&s, x.as_device_ptr(), pp, k, rows, 0.5)
                    .unwrap();
                mg.fast_mlp(&s, pp, plain[index], fused.then_some(plain[1]), k, n, rows)
                    .unwrap();
                let want = result(rows);
                mg.striped_mlp(
                    &s,
                    pp,
                    packed[index],
                    fused.then_some(packed[1]),
                    k,
                    n,
                    rows,
                    layout,
                    false,
                )
                .unwrap();
                assert!(result(rows) == want, "FAST {layout:?} {k} {rows}");
                if rows > 16 && rows != 32 && rows != 64 {
                    continue;
                }
                mg.pack_int(&s, x.as_device_ptr(), pp, k, rows, 0.5)
                    .unwrap();
                let m = plain[index];
                if rows <= 16 && fused {
                    mg.gate_up(
                        &s,
                        GateUp {
                            x: [pp; 2],
                            w: [m.weights, plain[1].weights],
                            sc: [m.scales, plain[1].scales],
                            g: [0.003; 2],
                            k: k as i32,
                            n: n as i32,
                            out: y,
                        },
                        rows,
                    )
                    .unwrap();
                } else {
                    mg.projection(
                        &s, pp, m.weights, m.scales, m.global, k as i32, n as i32, y, rows, true,
                    )
                    .unwrap();
                }
                let want = result(rows);
                if rows <= 16 {
                    mg.pack_nvfp4(&s, x.as_device_ptr(), pp, k, rows, 0.5)
                        .unwrap();
                    mg.striped_mlp(
                        &s,
                        pp,
                        packed[index],
                        fused.then_some(packed[1]),
                        k,
                        n,
                        rows,
                        layout,
                        true,
                    )
                    .unwrap();
                } else {
                    mg.striped_wide(&s, pp, packed[index], k, n, rows, layout, fused)
                        .unwrap();
                }
                assert!(result(rows) == want, "EXACT {layout:?} {k} {rows}");
            }
        }
    }
}

#[test]
fn draft_bf16_projections_match_full_mma_including_tail() {
    let _ctx = CudaContext::primary(&CudaDevice::get(0).unwrap()).unwrap();
    let s = CudaStream::new().unwrap();
    let ik = bare_cuda::kernels::InklingKernels::load().unwrap();
    ik.set_mma_prefill(true);
    let k = 6656;
    let x = buffer(&noise(16 * k, 53, 3.));
    let w = buffer(&noise(1664 * k, 99, 1.));
    for (m, n) in [(16, 1664), (15, 256)] {
        let blank = vec![0xab; 16 * n * 2];
        let out = buffer_u8(&blank);
        let mut results = Vec::new();
        for project in [
            bare_cuda::kernels::InklingKernels::linear_bf16_batched,
            bare_cuda::kernels::InklingKernels::draft_linear,
        ] {
            copy_to_device_sync(out.as_device_ptr(), &blank).unwrap();
            project(
                &ik,
                &s,
                x.as_device_ptr(),
                w.as_device_ptr(),
                m,
                k as i32,
                n as i32,
                out.as_device_ptr(),
            )
            .unwrap();
            s.synchronize().unwrap();
            results.push(read(&out, blank.len()));
        }
        assert!(results[0] == results[1], "draft {m}x{k}x{n}");
    }
}

/// One-hot rows expose each E2M1 value at every finite E4M3 scale without
/// allowing cancellation or a large partial sum to hide a conversion error.
#[test]
fn striped_decode_preserves_all_finite_block_products() {
    use bare_cuda::muse_glimmer_kernels::{Projection, GROUP};
    let _ctx = CudaContext::primary(&CudaDevice::get(0).unwrap()).unwrap();
    let s = CudaStream::new().unwrap();
    let mg = MuseGlimmerKernels::load().unwrap();
    const K: usize = 512;
    const N: usize = 256;
    let mut x = vec![0.; 16 * K];
    let mut weights = vec![0; N * K / 2];
    let mut scales = vec![0; N * K / 16];
    for i in 0..16 {
        x[i * K + i] = 1.;
    }
    for c in 0..N {
        scales[c * K / 16] = if c & 127 == 127 { 0 } else { c as u8 };
        for i in 0..8 {
            weights[c * K / 2 + i] = (2 * i + 16 * (2 * i + 1)) as u8;
        }
    }
    let (x, w, sc) = (buffer(&x), buffer_u8(&weights), buffer_u8(&scales));
    let tmp = DeviceBuffer::alloc(weights.len()).unwrap();
    let out = DeviceBuffer::alloc(16 * N * 2).unwrap();
    let m = Segments {
        w: w.as_device_ptr(),
        sc: sc.as_device_ptr(),
        out: [out.as_device_ptr(), 0, 0, 0],
        g: [1.; 4],
        end: [N as i32, 0, 0, 0],
        split: N as i32,
        gap: 0,
    };
    let project = |group, rows| {
        copy_to_device_sync(out.as_device_ptr(), &vec![0xab; 16 * N * 2]).unwrap();
        mg.fused(
            &s,
            x.as_device_ptr(),
            Projection::new(m, group),
            K as i32,
            rows,
        )
        .unwrap();
        s.synchronize().unwrap();
        read(&out, 16 * N * 2)
    };
    let expected = [15, 16].map(|rows| project(0, rows));
    let group = mg
        .stripe_projection(
            &s,
            [m.w, m.sc],
            K as u32,
            N as u32,
            tmp.as_device_ptr(),
            weights.len(),
        )
        .unwrap();
    assert_eq!(group, GROUP);
    s.synchronize().unwrap();
    for (rows, want) in [15, 16].into_iter().zip(expected) {
        assert!(project(group, rows) == want, "rows={rows}");
    }
}

/// Every reader of the striped BF16 projections against canonical weights.
#[test]
fn muse_glimmer_striped_projections_match_canonical_at_every_width() {
    use bare_cuda::muse_glimmer_kernels::{Projection, GROUP};
    let _ctx = CudaContext::primary(&CudaDevice::get(0).unwrap()).unwrap();
    let s = CudaStream::new().unwrap();
    let mg = MuseGlimmerKernels::load().unwrap();
    let g = buffer_u8(&0.003f32.to_le_bytes());
    let x = buffer(&noise(192 * 6656, 71, 3.));
    let packed = DeviceBuffer::alloc(192 * 6656 * 2).unwrap();
    let tmp = DeviceBuffer::alloc(1 << 20).unwrap();
    // (inputs, output rows, segments, scored columns, split, gap). The last case skips rows
    // like the draft shortlist, with a boundary inside a group.
    let all = usize::MAX;
    let cases: [(usize, usize, &[usize], usize, usize); 4] = [
        (6656, 1216, &[512, 64, 128, 512], all, 0),
        (4096, 832, &[832], all, 0),
        (6656, 1344, &[1344], all, 0),
        (6656, 1344, &[840], 616, 504),
    ];
    for (k, n, outputs, split, gap) in cases {
        let weights = random_bytes(k * n / 2, 72);
        let scales: Vec<u8> = random_bytes(k * n / 16, 73)
            .iter()
            .map(|b| 24 + b % 80)
            .collect();
        let plain = [buffer_u8(&weights), buffer_u8(&scales)];
        let striped = [buffer_u8(&weights), buffer_u8(&scales)];
        let ptrs = |b: &[DeviceBuffer; 2]| b.each_ref().map(|b| b.as_device_ptr());
        let stripe = |k: usize, n: usize, bytes: usize| {
            let (k, n) = (k as u32, n as u32);
            mg.stripe_projection(&s, ptrs(&striped), k, n, tmp.as_device_ptr(), bytes)
                .unwrap()
        };
        // Unsupported shapes stay canonical.
        assert_eq!(stripe(k + 256, n, 1 << 20), 0);
        assert_eq!(stripe(k, n + 8, 1 << 20), 0);
        assert_eq!(stripe(k, n, 64 * k / 2 - 1), 0);
        // Four groups at a time, then a partial chunk.
        assert_eq!(stripe(k, n, 4 * 64 * k / 2), GROUP);
        s.synchronize().unwrap();
        for (buffer, source, width) in [(&striped[0], &weights, 128), (&striped[1], &scales, 16)] {
            let (got, stripes) = (read(buffer, source.len()), k / 256);
            for (i, want) in source.chunks(width).enumerate() {
                let (row, stripe) = (i / stripes, i % stripes);
                let at = (row / 64 * 64 * stripes + stripe * 64 + row % 64) * width;
                assert!(
                    &got[at..at + width] == want,
                    "k={k} row={row} stripe={stripe}"
                );
            }
        }
        let columns: usize = outputs.iter().sum();
        let out = DeviceBuffer::alloc(192 * n * 2).unwrap();
        let blank = vec![0xaa; 192 * n * 2];
        let run = |f: &dyn Fn(u64)| {
            copy_to_device_sync(out.as_device_ptr(), &blank).unwrap();
            f(out.as_device_ptr());
            s.synchronize().unwrap();
            read(&out, blank.len())
        };
        let xp = x.as_device_ptr();
        let project = |b: &[DeviceBuffer; 2], group: i32, y: u64, rows: usize| {
            let [w, sc] = ptrs(b);
            let mut m = Segments {
                w,
                sc,
                out: [0; 4],
                g: [0.003, 0.004, 0.005, 0.006],
                end: [0; 4],
                split: split.min(i32::MAX as usize) as i32,
                gap: gap as i32,
            };
            let mut end = 0;
            for (i, n) in outputs.iter().enumerate() {
                m.out[i] = y + (end * rows * 2) as u64;
                end += n;
                m.end[i] = end as i32;
            }
            Projection::new(m, group)
        };
        for rows in 1..=64usize {
            let (k, r) = (k as i32, rows as u32);
            if rows > 16 && !matches!(rows, 17 | 31 | 32 | 33 | 48 | 49 | 63 | 64) {
                continue;
            }
            let fast = |b, group| {
                run(&|y| {
                    mg.wide_step_fused(&s, xp, project(b, group, y, rows), k, r)
                        .unwrap()
                })
            };
            let want = fast(&plain, 0);
            assert!(want[..rows * columns * 2].iter().any(|b| *b != 0xaa));
            assert!(
                fast(&striped, GROUP) == want,
                "FAST k={k} n={n} rows={rows}"
            );
            if rows <= 16 {
                let exact = |b, group| {
                    run(&|y| mg.fused(&s, xp, project(b, group, y, rows), k, r).unwrap())
                };
                assert!(
                    exact(&striped, GROUP) == exact(&plain, 0),
                    "EXACT k={k} n={n} rows={rows}"
                );
            }
        }
        if gap > 0 {
            continue;
        }
        // Prefill takes each matrix of a striped group on its own.
        let matrices = |b: &[DeviceBuffer; 2], y: u64, rows: usize| -> Vec<_> {
            let [w, sc] = ptrs(b);
            let mut first = 0;
            let mut at = |n: usize| {
                let start = first;
                first += n;
                FastProjection {
                    weights: w + (start * k / 2) as u64,
                    scales: sc + (start * k / 16) as u64,
                    global: g.as_device_ptr(),
                    out: y + (start * rows * 2) as u64,
                }
            };
            outputs.iter().map(|&n| (at(n), n as u32)).collect()
        };
        for rows in [17usize, 64, 65, 128, 192] {
            let fast = |b, group| {
                run(&|y| {
                    mg.fast_projections(&s, xp, &matrices(b, y, rows), k as u32, rows as u32, group)
                        .unwrap()
                })
            };
            assert!(
                fast(&striped, GROUP) == fast(&plain, 0),
                "FAST prefill k={k} n={n} rows={rows}"
            );
        }
        for rows in [32usize, 96, 192] {
            let (pp, r) = (packed.as_device_ptr(), rows as u32);
            mg.pack_wide(&s, xp, pp, k as u32, r).unwrap();
            let exact = |b, group| {
                run(&|y| {
                    for (m, n) in matrices(b, y, rows) {
                        mg.wide_projection(&s, pp, m, k as i32, n as i32, r, group)
                            .unwrap()
                    }
                })
            };
            assert!(
                exact(&striped, GROUP) == exact(&plain, 0),
                "EXACT prefill k={k} n={n} rows={rows}"
            );
        }
    }
}

/// The striped draft MLP kernel reads the same values as the canonical one.
#[test]
fn muse_glimmer_striped_draft_mlp_matches_canonical_bytes() {
    use bare_cuda::muse_glimmer_kernels::GROUP;
    let _ctx = CudaContext::primary(&CudaDevice::get(0).unwrap()).unwrap();
    let s = CudaStream::new().unwrap();
    let mg = MuseGlimmerKernels::load().unwrap();
    // The real gate and up shapes of one draft layer, sixteen rows.
    let (k, n, rows) = (6656usize, 19968usize, 16usize);
    let x = buffer(&noise(rows * k, 71, 3.));
    let globals = [0.003f32, 0.004];
    let weights = random_bytes(2 * k * n / 2, 74);
    let scales: Vec<u8> = random_bytes(2 * k * n / 16, 75)
        .iter()
        .map(|b| 24 + b % 80)
        .collect();
    let plain = [buffer_u8(&weights), buffer_u8(&scales)];
    let striped = [buffer_u8(&weights), buffer_u8(&scales)];
    let ptrs = |b: &[DeviceBuffer; 2]| b.each_ref().map(|b| b.as_device_ptr());
    // Gate and up stripe as one group; the boundary at 19968 rows is group-aligned,
    // so each matrix keeps its own base pointer.
    let [w, sc] = ptrs(&striped);
    let tmp = DeviceBuffer::alloc(1 << 22).unwrap();
    assert_eq!(
        mg.stripe_projection(&s, [w, sc], k as u32, 2 * n as u32, tmp.as_device_ptr(), 1 << 22)
            .unwrap(),
        GROUP
    );
    s.synchronize().unwrap();
    let len = rows * n * 2;
    let out = DeviceBuffer::alloc(len).unwrap();
    let run = |b: &[DeviceBuffer; 2], group: i32| {
        let [w, sc] = ptrs(b);
        copy_to_device_sync(out.as_device_ptr(), &vec![0xaa; len]).unwrap();
        mg.draft_mlp(
            &s,
            x.as_device_ptr(),
            [w, w + (k * n / 2) as u64],
            [sc, sc + (k * n / 16) as u64],
            globals,
            k as i32,
            n as i32,
            out.as_device_ptr(),
            group,
        )
        .unwrap();
        s.synchronize().unwrap();
        read(&out, len)
    };
    let want = run(&plain, 0);
    assert!(want[..].iter().any(|b| *b != 0xaa));
    assert_eq!(run(&striped, GROUP), want);
}

/// Micro-benchmark: EXACT striped MLP at real decode shapes (rows=16, Six
/// layout), gate/up fused + down. Prints best-of ms per launch pair.
#[test]
#[ignore = "micro-benchmark; run with --ignored --nocapture"]
fn muse_glimmer_exact_mlp_microbench() {
    use MlpLayout::*;
    const H: usize = 6656;
    const I: usize = 19968;
    const SIZE: usize = H * I;
    let _ctx = CudaContext::primary(&CudaDevice::get(0).unwrap()).unwrap();
    let s = CudaStream::new().unwrap();
    let mg = MuseGlimmerKernels::load().unwrap();
    let packed_w = buffer_u8(&random_bytes(3 * SIZE / 2, 15));
    let g = buffer_u8(&0.003f32.to_le_bytes());
    let x = buffer(&noise(16 * H, 42, 3.));
    let quant = DeviceBuffer::alloc(16 * I * 2).unwrap();
    let tmp = DeviceBuffer::alloc(SIZE / 4).unwrap();
    let out = DeviceBuffer::alloc(16 * I * 2).unwrap();
    let scales: Vec<u8> = random_bytes(3 * SIZE / 16, 33)
        .iter()
        .map(|b| 64 + b % 63)
        .collect();
    let packed_sc = buffer_u8(&scales);
    let packed = std::array::from_fn(|i| FastProjection {
        weights: packed_w.as_device_ptr() + (i * SIZE / 2) as u64,
        scales: packed_sc.as_device_ptr() + (i * SIZE / 16) as u64,
        global: g.as_device_ptr(),
        out: out.as_device_ptr(),
    });
    assert_eq!(
        mg.prepare_mlp(
            &s,
            packed,
            H as u32,
            I as u32,
            tmp.as_device_ptr(),
            SIZE / 4
        )
        .unwrap(),
        [Six, Six]
    );
    s.synchronize().unwrap();
    let pp = quant.as_device_ptr();
    mg.pack_nvfp4(&s, x.as_device_ptr(), pp, H as u32, 16, 0.5)
        .unwrap();
    let gate_up_ms = timed(&s, 20, || {
        mg.striped_mlp(
            &s,
            pp,
            packed[0],
            Some(packed[1]),
            H as u32,
            I as u32,
            16,
            Six,
            true,
        )
        .unwrap();
    });
    mg.pack_nvfp4(&s, out.as_device_ptr(), pp, I as u32, 16, 0.5)
        .unwrap();
    let down_ms = timed(&s, 20, || {
        mg.striped_mlp(&s, pp, packed[2], None, I as u32, H as u32, 16, Six, true)
            .unwrap();
    });
    println!(
        "EXACT MLP rows=16 Six: gate_up {gate_up_ms:.4} ms, down {down_ms:.4} ms, pair {:.4} ms",
        gate_up_ms + down_ms
    );
}

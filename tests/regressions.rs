use magspec::*;

#[test]
fn stft_columns_match_individual_frames() {
    let len = 64;
    let hop_size = 13;
    let plan = Magspec::make_forward_f32(StftOptions {
        len,
        hop_size,
        window: StftWindow::Blackman,
        normalize: true,
        modulation: true,
    })
    .unwrap();
    let signal: Vec<_> = (0..len + 38 * hop_size)
        .map(|i| ((i * 17) % 103) as f32 - 51.0)
        .collect();
    let complex = plan.execute(&signal).unwrap();
    let magnitude = plan.execute_magnitude(&signal).unwrap();
    // The last block has one group of four and three remaining columns.
    assert_eq!((complex.width, complex.height), (39, len / 2 + 1));
    for (col, samples) in signal.windows(len).step_by(hop_size).enumerate() {
        let frame = plan.execute(samples).unwrap();
        let mag = plan.execute_magnitude(samples).unwrap();
        for bin in 0..complex.height {
            let index = bin * complex.width + col;
            assert_eq!(complex.data.borrow()[index], frame.data.borrow()[bin]);
            assert_eq!(magnitude.data.borrow()[index], mag.data.borrow()[bin]);
        }
    }
}

#[test]
fn short_stft_matches_explicit_padding_with_reused_scratch() {
    for modulation in [false, true] {
        let plan = Magspec::make_forward_f64(StftOptions {
            len: 63,
            hop_size: 8,
            window: StftWindow::Hamming,
            normalize: false,
            modulation,
        })
        .unwrap();
        let mut scratch = vec![num_complex::Complex::new(1.0, -1.0); plan.forward_scratch_size()];
        let mut output = plan.new_complex_frame(63).unwrap();
        for n in [62, 32, 12, 0] {
            let mut input: Vec<_> = (0..n).map(|i| i as f64 + 1.0).collect();
            plan.execute_with_scratch(&input, &mut output, &mut scratch)
                .unwrap();
            input.resize(63, 0.0);
            let expected = plan.execute(&input).unwrap();
            assert_eq!(output.data.borrow(), expected.data.borrow());
        }
    }
}

#[test]
fn short_input_stft() {
    let p = Magspec::make_forward_f32(StftOptions {
        len: 64,
        hop_size: 16,
        window: StftWindow::Hann,
        normalize: false,
        modulation: false,
    })
    .unwrap();
    let r = p.execute(&[1.0f32; 10]).unwrap();
    assert_eq!(r.width, 1);
}
#[test]
fn short_input_cepstrogram() {
    let p = Magspec::make_cepstrogram_f32(StftOptions {
        len: 64,
        hop_size: 16,
        window: StftWindow::Hann,
        normalize: false,
        modulation: false,
    })
    .unwrap();
    assert_eq!(p.output_width(10), 1);
    let r = p.execute(&[1.0f32; 10]).unwrap();
    assert_eq!(r.width, 1);
    let mut padded = [0.0f32; 64];
    padded[..10].fill(1.0);
    let expected = p.execute(&padded).unwrap();
    assert_eq!(r.data.borrow(), expected.data.borrow());
}
#[test]
fn mel_non_pow2() {
    let fft = 400usize;
    let h = fft / 2 + 1;
    let data = vec![1.0f32; h * 3];
    let frame = StftFrame {
        data: std::borrow::Cow::Borrowed(&data),
        width: 3,
        height: h,
    };
    let args = MelFilterbankArgs {
        sample_rate: 16000.0,
        fft_size: fft,
        num_mel_bins: 80,
        f_min: 0.0,
        f_max: None,
        norm: MelNorm::Slaney,
        scale: MelScale::Slaney,
    };
    args.apply(&frame).unwrap();
}

/// With `modulation`, the centre sample of an odd-length frame must land on
/// DFT index 0, so an impulse at the frame centre has a purely real spectrum.
#[test]
fn modulation_odd_length_centres_frame() {
    let n = 63usize;
    let p = Magspec::make_forward_f64(StftOptions {
        len: n,
        hop_size: n,
        window: StftWindow::Hann,
        normalize: false,
        modulation: true,
    })
    .unwrap();
    let mut signal = vec![0.0f64; n];
    signal[n / 2] = 1.0;
    let r = p.execute(&signal).unwrap();
    let data = r.data.borrow();
    let dc = data[0].re;
    assert!(
        dc.abs() > 0.5,
        "centre window weight unexpectedly small: {dc}"
    );
    for c in data.iter() {
        assert!(c.im.abs() < 1e-9, "non-zero phase: {c:?}");
        assert!((c.re - dc).abs() < 1e-9, "non-flat spectrum: {c:?}");
    }
}

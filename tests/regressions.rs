use magspec::*;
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

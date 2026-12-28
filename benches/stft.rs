//! Run with `cargo bench --bench stft`. Timings exclude planning and allocation.
use magspec::{Magspec, StftExecutor, StftOptions, StftWindow};
use num_complex::Complex;
use std::hint::black_box;
use std::time::{Duration, Instant};

fn median(mut run: impl FnMut()) -> Duration {
    run();
    let mut times = [Duration::ZERO; 9];
    for time in &mut times {
        let start = Instant::now();
        for _ in 0..5 {
            run();
        }
        *time = start.elapsed() / 5;
    }
    times.sort_unstable();
    times[times.len() / 2]
}

fn measure<T: Default + Copy>(plan: &dyn StftExecutor<T>, input: &[T]) {
    let mut scratch = vec![Complex::default(); plan.forward_scratch_size()];
    let mut mag = plan.new_frame(input.len()).unwrap();
    let magnitude = median(|| {
        plan.execute_magnitude_with_scratch(black_box(input), &mut mag, &mut scratch)
            .unwrap();
        black_box(mag.data.borrow());
    });
    let mut spectrum = plan.new_complex_frame(input.len()).unwrap();
    let complex = median(|| {
        plan.execute_with_scratch(black_box(input), &mut spectrum, &mut scratch)
            .unwrap();
        black_box(spectrum.data.borrow());
    });
    println!(
        "{}  {:>6} frames  magnitude {:>10.3?}  complex {:>10.3?}",
        std::any::type_name::<T>(),
        mag.width,
        magnitude,
        complex
    );
}

fn main() {
    if !std::env::args().any(|arg| arg == "--bench") {
        return;
    }
    let input: Vec<_> = (0..480_000usize)
        .map(|i| (i * 97 % 1009) as f32 / 504.0 - 1.0)
        .collect();
    let input64: Vec<_> = input.iter().copied().map(f64::from).collect();
    for (len, hop_size) in [
        (256, 32),
        (400, 160),
        (1024, 256),
        (2048, 512),
        (4096, 1024),
        (8192, 2048),
    ] {
        let options = StftOptions {
            len,
            hop_size,
            window: StftWindow::Blackman,
            normalize: true,
            modulation: false,
        };
        println!("FFT {len}, hop {hop_size}");
        measure(Magspec::make_forward_f32(options).unwrap().as_ref(), &input);
        measure(
            Magspec::make_forward_f64(options).unwrap().as_ref(),
            &input64,
        );
    }
}

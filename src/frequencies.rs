/*
 * // Copyright (c) Radzivon Bartoshyk 3/2026. All rights reserved.
 * //
 * // Redistribution and use in source and binary forms, with or without modification,
 * // are permitted provided that the following conditions are met:
 * //
 * // 1.  Redistributions of source code must retain the above copyright notice, this
 * // list of conditions and the following disclaimer.
 * //
 * // 2.  Redistributions in binary form must reproduce the above copyright notice,
 * // this list of conditions and the following disclaimer in the documentation
 * // and/or other materials provided with the distribution.
 * //
 * // 3.  Neither the name of the copyright holder nor the names of its
 * // contributors may be used to endorse or promote products derived from
 * // this software without specific prior written permission.
 * //
 * // THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * // AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * // IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * // DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * // FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * // DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * // SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * // CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * // OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * // OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */
use crate::error::try_vec;
use crate::mla::fmla;
use crate::{BufferStoreMut, MagspecError, StftFrame, StftFrameMut};
use num_complex::Complex;
use num_traits::Zero;

/// Sample types a frequency-axis transform (remap, mel) can operate on.
pub(crate) trait SpecSample: Copy + Zero {
    /// `*acc += weight * value`
    fn accum(acc: &mut Self, weight: f32, value: Self);
    /// Clamps `self` into the range spanned by `a` and `b`.
    /// Identity for complex values, which have no ordering.
    fn clamp_between(self, a: Self, b: Self) -> Self;
}

impl SpecSample for f32 {
    #[inline(always)]
    fn accum(acc: &mut Self, weight: f32, value: Self) {
        *acc = fmla(weight, value, *acc);
    }

    #[inline(always)]
    fn clamp_between(self, a: Self, b: Self) -> Self {
        self.max(a.min(b)).min(a.max(b))
    }
}

impl SpecSample for f64 {
    #[inline(always)]
    fn accum(acc: &mut Self, weight: f32, value: Self) {
        *acc = fmla(weight as f64, value, *acc);
    }

    #[inline(always)]
    fn clamp_between(self, a: Self, b: Self) -> Self {
        self.max(a.min(b)).min(a.max(b))
    }
}

impl SpecSample for Complex<f32> {
    #[inline(always)]
    fn accum(acc: &mut Self, weight: f32, value: Self) {
        acc.re = fmla(weight, value.re, acc.re);
        acc.im = fmla(weight, value.im, acc.im);
    }

    #[inline(always)]
    fn clamp_between(self, _: Self, _: Self) -> Self {
        self
    }
}

impl SpecSample for Complex<f64> {
    #[inline(always)]
    fn accum(acc: &mut Self, weight: f32, value: Self) {
        let w = weight as f64;
        acc.re = fmla(w, value.re, acc.re);
        acc.im = fmla(w, value.im, acc.im);
    }

    #[inline(always)]
    fn clamp_between(self, _: Self, _: Self) -> Self {
        self
    }
}

/// One output row of a frequency-axis transform: a weighted sum of the
/// contiguous input rows `start..start + weights.len()`, optionally clamped
/// to the range spanned by two input rows.
#[derive(Debug, Clone)]
pub(crate) struct SparseRow {
    pub(crate) start: usize,
    pub(crate) weights: Vec<f32>,
    pub(crate) clamp: Option<(usize, usize)>,
}

impl SparseRow {
    /// Builds a row from `(index, weight)` taps; repeated indices are summed.
    fn from_taps(taps: &[(usize, f32)]) -> SparseRow {
        let start = taps.iter().map(|t| t.0).min().unwrap_or(0);
        let end = taps.iter().map(|t| t.0).max().unwrap_or(0);
        let mut weights = vec![0f32; end - start + 1];
        for &(k, w) in taps {
            weights[k - start] += w;
        }
        SparseRow {
            start,
            weights,
            clamp: None,
        }
    }
}

pub(crate) fn validate_frame<T>(frame: &StftFrame<'_, T>) -> Result<(), MagspecError>
where
    [T]: ToOwned,
{
    if frame.width == 0 || frame.height == 0 {
        return Err(MagspecError::InvalidFrame(format!(
            "frame dimensions are zero (width={}, height={})",
            frame.width, frame.height
        )));
    }
    if frame.data.len() != frame.width * frame.height {
        return Err(MagspecError::InvalidFrame(format!(
            "data length {} does not match width * height = {}",
            frame.data.len(),
            frame.width * frame.height
        )));
    }
    Ok(())
}

/// Applies `rows` to the frequency axis of `frame` (row-major, one row per bin).
pub(crate) fn apply_sparse_rows<T: SpecSample>(
    rows: &[SparseRow],
    num_bins_in: usize,
    frame: &StftFrame<'_, T>,
) -> Result<StftFrameMut<'static, T>, MagspecError>
where
    [T]: ToOwned<Owned = Vec<T>>,
{
    validate_frame(frame)?;
    if frame.height != num_bins_in {
        return Err(MagspecError::InvalidFrame(format!(
            "frame height (freq bins) is {} but the transform expects {}",
            frame.height, num_bins_in
        )));
    }
    let width = frame.width;
    let data = frame.data.as_ref();
    let mut out = try_vec![T::zero(); rows.len() * width];

    for (row, out_row) in rows.iter().zip(out.chunks_exact_mut(width)) {
        for (k, &weight) in row.weights.iter().enumerate() {
            if weight == 0.0 {
                continue;
            }
            let src = &data[(row.start + k) * width..][..width];
            for (dst, &s) in out_row.iter_mut().zip(src.iter()) {
                T::accum(dst, weight, s);
            }
        }
        if let Some((a, b)) = row.clamp {
            let ra = &data[a * width..][..width];
            let rb = &data[b * width..][..width];
            for ((dst, &va), &vb) in out_row.iter_mut().zip(ra.iter()).zip(rb.iter()) {
                *dst = dst.clamp_between(va, vb);
            }
        }
    }

    Ok(StftFrameMut {
        data: BufferStoreMut::Owned(out),
        width,
        height: rows.len(),
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FreqInterpMethod {
    /// Linear interpolation between adjacent frequency bins.
    Bilinear,
    /// Catmull-Rom cubic interpolation across 4 adjacent frequency bins.
    ///
    /// The result is clamped to the range of the two bins it lies between,
    /// so it never overshoots (a non-negative magnitude stays non-negative).
    /// Complex values are not clamped.
    CatmullRom,
}

/// Arguments for log-scale frequency axis remapping.
///
/// Where output bins are narrower than input bins (low frequencies) each
/// output bin is interpolated with `method`. Where they are wider (high
/// frequencies) each output bin is a triangle-weighted average of all input
/// bins between its neighbors, so narrow peaks are never skipped.
#[derive(Debug, Clone, Copy)]
pub struct FreqRemapArgs {
    /// Sample rate of the original audio signal in Hz.
    pub sample_rate: f32,
    /// FFT size used to produce the STFT frame. Determines Hz-per-bin spacing
    /// as `sample_rate / fft_size`.
    pub fft_size: usize,
    /// Lowest output frequency in Hz. Must be > 0 and < `f_max`.
    pub f_min: f32,
    /// Highest output frequency in Hz. Must be <= `sample_rate / 2` (Nyquist).
    pub f_max: f32,
    /// Number of output frequency bins.
    pub num_bins_out: usize,
    /// Interpolation method used where output bins are narrower than input bins.
    pub method: FreqInterpMethod,
}

/// A prepared log-frequency remap, reusable across frames with the same height.
#[derive(Debug, Clone)]
pub struct FreqRemap {
    rows: Vec<SparseRow>,
    num_bins_in: usize,
}

impl FreqRemapArgs {
    /// Precomputes the remap for frames with `num_bins_in` frequency bins
    /// (normally `fft_size / 2 + 1`).
    pub fn make_remap(&self, num_bins_in: usize) -> Result<FreqRemap, MagspecError> {
        Ok(FreqRemap {
            rows: build_remap_rows(self, num_bins_in)?,
            num_bins_in,
        })
    }

    pub fn apply_complex(
        &self,
        frame: &StftFrame<'_, Complex<f32>>,
    ) -> Result<StftFrameMut<'static, Complex<f32>>, MagspecError> {
        remap_once(frame, self)
    }

    pub fn apply_complex_f64(
        &self,
        frame: &StftFrame<'_, Complex<f64>>,
    ) -> Result<StftFrameMut<'static, Complex<f64>>, MagspecError> {
        remap_once(frame, self)
    }

    pub fn apply(
        &self,
        frame: &StftFrame<'_, f32>,
    ) -> Result<StftFrameMut<'static, f32>, MagspecError> {
        remap_once(frame, self)
    }

    pub fn apply_f64(
        &self,
        frame: &StftFrame<'_, f64>,
    ) -> Result<StftFrameMut<'static, f64>, MagspecError> {
        remap_once(frame, self)
    }
}

impl FreqRemap {
    /// Number of input frequency bins this remap expects.
    pub fn num_bins_in(&self) -> usize {
        self.num_bins_in
    }

    /// Number of output frequency bins.
    pub fn num_bins_out(&self) -> usize {
        self.rows.len()
    }

    pub fn apply(
        &self,
        frame: &StftFrame<'_, f32>,
    ) -> Result<StftFrameMut<'static, f32>, MagspecError> {
        apply_sparse_rows(&self.rows, self.num_bins_in, frame)
    }

    pub fn apply_f64(
        &self,
        frame: &StftFrame<'_, f64>,
    ) -> Result<StftFrameMut<'static, f64>, MagspecError> {
        apply_sparse_rows(&self.rows, self.num_bins_in, frame)
    }

    pub fn apply_complex(
        &self,
        frame: &StftFrame<'_, Complex<f32>>,
    ) -> Result<StftFrameMut<'static, Complex<f32>>, MagspecError> {
        apply_sparse_rows(&self.rows, self.num_bins_in, frame)
    }

    pub fn apply_complex_f64(
        &self,
        frame: &StftFrame<'_, Complex<f64>>,
    ) -> Result<StftFrameMut<'static, Complex<f64>>, MagspecError> {
        apply_sparse_rows(&self.rows, self.num_bins_in, frame)
    }
}

/// Remap the frequency axis of an STFT frame from linear to log scale.
pub fn remap_freq_log_interp_complex(
    frame: &StftFrame<'_, Complex<f32>>,
    args: &FreqRemapArgs,
) -> Result<StftFrameMut<'static, Complex<f32>>, MagspecError> {
    remap_once(frame, args)
}

/// Remap the frequency axis of an STFT frame from linear to log scale.
pub fn remap_freq_log_interp_complex_f64(
    frame: &StftFrame<'_, Complex<f64>>,
    args: &FreqRemapArgs,
) -> Result<StftFrameMut<'static, Complex<f64>>, MagspecError> {
    remap_once(frame, args)
}

/// Remap the frequency axis of an STFT frame from linear to log scale.
pub fn remap_freq_log_interp(
    frame: &StftFrame<'_, f32>,
    args: &FreqRemapArgs,
) -> Result<StftFrameMut<'static, f32>, MagspecError> {
    remap_once(frame, args)
}

/// Remap the frequency axis of an STFT frame from linear to log scale.
pub fn remap_freq_log_interp_f64(
    frame: &StftFrame<'_, f64>,
    args: &FreqRemapArgs,
) -> Result<StftFrameMut<'static, f64>, MagspecError> {
    remap_once(frame, args)
}

fn remap_once<T: SpecSample>(
    frame: &StftFrame<'_, T>,
    args: &FreqRemapArgs,
) -> Result<StftFrameMut<'static, T>, MagspecError>
where
    [T]: ToOwned<Owned = Vec<T>>,
{
    validate_frame(frame)?;
    let rows = build_remap_rows(args, frame.height)?;
    apply_sparse_rows(&rows, frame.height, frame)
}

fn build_remap_rows(
    args: &FreqRemapArgs,
    num_bins_in: usize,
) -> Result<Vec<SparseRow>, MagspecError> {
    if num_bins_in == 0 {
        return Err(MagspecError::InvalidRemapArgs(
            "num_bins_in must be > 0".into(),
        ));
    }
    if args.fft_size == 0 {
        return Err(MagspecError::InvalidRemapArgs(
            "fft_size must be > 0".into(),
        ));
    }
    if !(args.sample_rate > 0.0 && args.sample_rate.is_finite()) {
        return Err(MagspecError::InvalidRemapArgs(format!(
            "sample_rate must be finite and > 0, got {}",
            args.sample_rate
        )));
    }
    if args.num_bins_out < 2 {
        return Err(MagspecError::InvalidRemapArgs(
            "num_bins_out must be >= 2".into(),
        ));
    }
    if !(args.f_min > 0.0 && args.f_min.is_finite()) {
        return Err(MagspecError::InvalidRemapArgs(format!(
            "f_min must be finite and > 0, got {}",
            args.f_min
        )));
    }
    if !(args.f_max > args.f_min && args.f_max.is_finite()) {
        return Err(MagspecError::InvalidRemapArgs(format!(
            "f_max ({}) must be finite and > f_min ({})",
            args.f_max, args.f_min
        )));
    }
    let nyquist = args.sample_rate / 2.0;
    if args.f_max > nyquist * (1.0 + 1e-6) + 1e-3 {
        return Err(MagspecError::InvalidRemapArgs(format!(
            "f_max ({}) exceeds Nyquist ({nyquist})",
            args.f_max
        )));
    }

    let n_out = args.num_bins_out;
    let last_bin = (num_bins_in - 1) as f64;
    let bin_hz = args.sample_rate as f64 / args.fft_size as f64;
    let f_min = args.f_min as f64;
    let ratio = (args.f_max as f64 / f_min).powf(1.0 / (n_out - 1) as f64);
    // Output bin centres in input-bin units, including one virtual neighbour on each side.
    let centre = |j: isize| f_min * ratio.powf(j as f64) / bin_hz;

    let mut rows = Vec::with_capacity(n_out);
    for j in 0..n_out as isize {
        let c = centre(j);
        let (left, right) = (centre(j - 1), centre(j + 1));

        // Output bins wider than input bins: triangle-weighted average.
        if right - c > 1.0 {
            let k0 = left.ceil().max(0.0) as usize;
            let k1 = right.floor().min(last_bin);
            if k1 >= k0 as f64 {
                let k1 = k1 as usize;
                let mut taps = Vec::with_capacity(k1 - k0 + 1);
                let mut sum = 0f64;
                for k in k0..=k1 {
                    let kf = k as f64;
                    let w = if kf <= c {
                        (kf - left) / (c - left)
                    } else {
                        (right - kf) / (right - c)
                    };
                    if w > 0.0 {
                        taps.push((k, w));
                        sum += w;
                    }
                }
                if sum > 0.0 {
                    let taps: Vec<(usize, f32)> =
                        taps.iter().map(|&(k, w)| (k, (w / sum) as f32)).collect();
                    rows.push(SparseRow::from_taps(&taps));
                    continue;
                }
            }
        }

        // Output bins narrower than input bins: interpolate.
        let frac = c.clamp(0.0, last_bin);
        let lo = frac.floor() as usize;
        let hi = (lo + 1).min(num_bins_in - 1);
        let t = (frac - lo as f64) as f32;
        let row = match args.method {
            FreqInterpMethod::Bilinear => SparseRow::from_taps(&[(lo, 1.0 - t), (hi, t)]),
            FreqInterpMethod::CatmullRom => {
                let i0 = lo.saturating_sub(1);
                let i3 = (lo + 2).min(num_bins_in - 1);
                let t2 = t * t;
                let t3 = t2 * t;
                let w0 = fmla(-0.5, t3, fmla(1.0, t2, -0.5 * t));
                let w1 = fmla(1.5, t3, fmla(-2.5, t2, 1.0));
                let w2 = fmla(-1.5, t3, fmla(2.0, t2, 0.5 * t));
                let w3 = fmla(0.5, t3, -0.5 * t2);
                let mut row = SparseRow::from_taps(&[(i0, w0), (lo, w1), (hi, w2), (i3, w3)]);
                row.clamp = Some((lo, hi));
                row
            }
        };
        rows.push(row);
    }
    Ok(rows)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(data: &[f32], args: FreqRemapArgs) -> Vec<f32> {
        let frame = StftFrame {
            data: std::borrow::Cow::Borrowed(data),
            width: 1,
            height: data.len(),
        };
        args.apply(&frame).unwrap().data.borrow().to_vec()
    }

    fn args(method: FreqInterpMethod, f_min: f32, n: usize) -> FreqRemapArgs {
        FreqRemapArgs {
            sample_rate: 44100.0,
            fft_size: 4096,
            f_min,
            f_max: 22050.0,
            num_bins_out: n,
            method,
        }
    }

    #[test]
    fn no_identity_shortcut() {
        // A log remap with a tiny f_min must still be log-spaced.
        let ramp: Vec<f32> = (0..2049).map(|k| k as f32).collect();
        let a = run(&ramp, args(FreqInterpMethod::Bilinear, 0.01, 2049));
        let b = run(&ramp, args(FreqInterpMethod::Bilinear, 0.02, 2049));
        assert!(a[1000] < 10.0 && b[1000] < 10.0, "{} {}", a[1000], b[1000]);
    }

    #[test]
    fn catmull_rom_does_not_overshoot() {
        let mut spike = vec![0f32; 2049];
        spike[200] = 1.0;
        let a = FreqRemapArgs {
            f_min: 1000.0,
            f_max: 4000.0,
            num_bins_out: 2000,
            ..args(FreqInterpMethod::CatmullRom, 1000.0, 2000)
        };
        let out = run(&spike, a);
        assert!(out.iter().all(|&v| (0.0..=1.0).contains(&v)));
        assert!(out.iter().any(|&v| v > 0.9));
    }

    #[test]
    fn high_frequency_tones_survive() {
        for method in [FreqInterpMethod::Bilinear, FreqInterpMethod::CatmullRom] {
            for k in 1000..2048 {
                let mut s = vec![0f32; 2049];
                s[k] = 1.0;
                let out = run(&s, args(method, 20.0, 256));
                assert!(out.iter().any(|&v| v > 0.0), "tone at bin {k} vanished");
            }
        }
    }

    #[test]
    fn flat_spectrum_stays_flat() {
        let flat = vec![3f32; 2049];
        for method in [FreqInterpMethod::Bilinear, FreqInterpMethod::CatmullRom] {
            let out = run(&flat, args(method, 20.0, 256));
            assert!(out.iter().all(|&v| (v - 3.0).abs() < 1e-4), "{out:?}");
        }
    }

    #[test]
    fn rejects_f_max_above_nyquist() {
        let a = FreqRemapArgs {
            f_max: 30000.0,
            ..args(FreqInterpMethod::Bilinear, 20.0, 256)
        };
        assert!(a.make_remap(2049).is_err());
    }
}

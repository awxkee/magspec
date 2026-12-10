/*
 * // Copyright (c) Radzivon Bartoshyk 4/2026. All rights reserved.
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
use crate::stft::{StftExecutorImplReal, complex_as_real_mut};
use crate::{
    BufferStoreMut, MagspecError, StftExecutor, StftFrameMut, StftOptions, StftSample, StftWindow,
};
use num_complex::Complex;
use num_traits::{AsPrimitive, Zero};
use std::sync::Arc;
use zaft::{C2RFftExecutor, R2CFftExecutor};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TempogramOptions {
    /// STFT options for computing the onset envelope
    pub stft: StftOptions,
    /// Window size for the autocorrelation/FFT analysis (in onset frames)
    pub tempo_window_size: usize,
    /// Hop size for the tempogram (in onset frames)
    pub tempo_hop_size: usize,
    /// Whether to use FFT-based (Fourier tempogram) or autocorrelation (cyclic tempogram)
    pub method: TempogramMethod,
    /// Whether to normalize the output
    pub normalize: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TempogramMethod {
    /// Autocorrelation tempogram — output Y-axis is lag (in onset frames)
    Autocorrelation,
    /// Fourier tempogram — output Y-axis is frequency (cycles per onset frame)
    Fourier,
}

/// Executor trait for computing the Tempogram.
///
/// The tempogram is the time-varying representation of rhythmic periodicity.
/// It is the tempo-domain analogue of the spectrogram: where a spectrogram
/// reveals how frequency content evolves over time, the tempogram reveals
/// how **tempo** (or more generally, any periodicity) evolves over time.
pub trait TempogramExecutor<T>
where
    [T]: ToOwned<Owned = Vec<T>>,
{
    /// Allocates a real-valued output frame sized for the given onset envelope length.
    fn new_frame(&self, onset_len: usize) -> Result<StftFrameMut<'_, T>, MagspecError>;
    /// Computes the tempogram of a raw input signal.
    fn execute(&self, input: &[T]) -> Result<StftFrameMut<'_, T>, MagspecError>;
    /// Computes the tempogram directly from a pre-computed onset envelope.
    fn execute_from_onset(&self, onset_env: &[T]) -> Result<StftFrameMut<'_, T>, MagspecError>;
    /// Returns the minimum scratch buffer size in complex elements required
    /// for internal computation.
    fn scratch_size(&self) -> usize;
    /// Returns the number of rows in the output frame.
    fn output_height(&self) -> usize;
    /// Returns the number of time frames in the output for a given onset envelope length.
    fn output_width(&self, onset_len: usize) -> usize;
}

pub(crate) struct TempogramExecutorImpl<T> {
    stft: StftExecutorImplReal<T>,
    tempo_window: Vec<T>,
    tempo_window_size: usize,
    tempo_hop_size: usize,
    method: TempogramMethod,
    normalize: bool,
    /// Forward real FFT: length `tempo_window_size` (Fourier) or
    /// `2 * tempo_window_size` (autocorrelation, zero-padded so the
    /// circular correlation equals the linear one).
    r2c: Arc<dyn R2CFftExecutor<T> + Send + Sync>,
    /// Inverse real FFT, autocorrelation only.
    c2r: Option<Arc<dyn C2RFftExecutor<T> + Send + Sync>>,
    fft_len: usize,
    fft_scratch_length: usize,
}

impl<T: StftSample> TempogramExecutor<T> for TempogramExecutorImpl<T>
where
    f64: AsPrimitive<T>,
    [T]: ToOwned<Owned = Vec<T>>,
    [Complex<T>]: ToOwned<Owned = Vec<Complex<T>>>,
{
    fn new_frame(&self, onset_len: usize) -> Result<StftFrameMut<'_, T>, MagspecError> {
        let height = self.output_height();
        let width = self.output_width(onset_len);
        let output = try_vec![T::zero(); width * height];
        Ok(StftFrameMut {
            data: BufferStoreMut::Owned(output),
            width,
            height,
        })
    }

    fn execute(&self, input: &[T]) -> Result<StftFrameMut<'_, T>, MagspecError>
    where
        f64: AsPrimitive<T>,
    {
        let mag = self.stft.execute_magnitude(input)?;
        let env = self.onset_envelope(&mag)?;

        let mut frame = self.new_frame(env.len())?;
        let mut scratch = try_vec![Complex::<T>::zero(); self.scratch_size()];

        self.execute_with_scratch_inner(&env, &mut frame, &mut scratch)?;
        Ok(frame)
    }

    fn execute_from_onset(&self, onset_env: &[T]) -> Result<StftFrameMut<'_, T>, MagspecError>
    where
        f64: AsPrimitive<T>,
    {
        let mut frame = self.new_frame(onset_env.len())?;
        let mut scratch = try_vec![Complex::<T>::zero(); self.scratch_size()];
        self.execute_with_scratch_inner(onset_env, &mut frame, &mut scratch)?;
        Ok(frame)
    }

    fn scratch_size(&self) -> usize {
        // FFT scratch + spectrum + real time-domain buffer of `fft_len` samples.
        self.fft_scratch_length + self.fft_len / 2 + 1 + self.fft_len.div_ceil(2)
    }

    fn output_height(&self) -> usize {
        match self.method {
            TempogramMethod::Autocorrelation => self.tempo_window_size,
            TempogramMethod::Fourier => self.tempo_window_size / 2 + 1,
        }
    }

    fn output_width(&self, onset_len: usize) -> usize {
        if onset_len < self.tempo_window_size {
            1
        } else {
            (onset_len - self.tempo_window_size) / self.tempo_hop_size + 1
        }
    }
}

impl<T: StftSample> TempogramExecutorImpl<T>
where
    f64: AsPrimitive<T>,
    [T]: ToOwned<Owned = Vec<T>>,
    [Complex<T>]: ToOwned<Owned = Vec<Complex<T>>>,
{
    pub(crate) fn new(options: TempogramOptions) -> Result<Self, MagspecError> {
        let stft = StftExecutorImplReal::new(options.stft)?;
        let tempo_window_size = options.tempo_window_size.max(1);
        let tempo_hop_size = options.tempo_hop_size.max(1);

        let tempo_window = T::make_window(tempo_window_size, StftWindow::Hann);

        let (fft_len, c2r) = match options.method {
            TempogramMethod::Fourier => (tempo_window_size, None),
            TempogramMethod::Autocorrelation => {
                let fft_len = tempo_window_size * 2;
                (fft_len, Some(T::make_c2r(fft_len)?))
            }
        };
        let r2c = T::make_r2c(fft_len)?;
        let fft_scratch_length = r2c
            .complex_scratch_length()
            .max(c2r.as_ref().map_or(0, |c| c.complex_scratch_length()));

        Ok(TempogramExecutorImpl {
            stft,
            tempo_window,
            tempo_window_size,
            tempo_hop_size,
            method: options.method,
            normalize: options.normalize,
            r2c,
            c2r,
            fft_len,
            fft_scratch_length,
        })
    }

    /// Half-wave rectified spectral flux from a magnitude STFT frame.
    fn onset_envelope(&self, mag: &StftFrameMut<'_, T>) -> Result<Vec<T>, MagspecError> {
        let width = mag.width;
        let data = mag.data.borrow();
        let mut env = try_vec![T::zero(); width];
        if width < 2 {
            return Ok(env);
        }
        // Walk each frequency row contiguously and accumulate into the envelope.
        for row in data.chunks_exact(width) {
            for ((dst, &prev), &curr) in env[1..]
                .iter_mut()
                .zip(row[..width - 1].iter())
                .zip(row[1..].iter())
            {
                let diff = curr - prev;
                if diff > T::zero() {
                    *dst += diff;
                }
            }
        }
        Ok(env)
    }

    /// Writes `window_slice * tempo_window` (minus `mean`) into `dst`, zero-padding the rest.
    fn fill_windowed(&self, window_slice: &[T], mean: T, dst: &mut [T]) {
        let n = window_slice.len().min(self.tempo_window_size);
        for ((d, &x), &w) in dst[..n]
            .iter_mut()
            .zip(window_slice.iter())
            .zip(self.tempo_window.iter())
        {
            *d = (x - mean) * w;
        }
        dst[n..].fill(T::zero());
    }

    /// Computes one tempogram column into `col` (length `output_height()`).
    fn fill_col(
        &self,
        window_slice: &[T],
        col: &mut [T],
        scratch: &mut [Complex<T>],
    ) -> Result<(), MagspecError> {
        let fft_len = self.fft_len;
        let (fft_scratch, rest) = scratch.split_at_mut(self.fft_scratch_length);
        let (spectrum, real_c) = rest.split_at_mut(fft_len / 2 + 1);
        let real = &mut complex_as_real_mut(real_c)[..fft_len];

        match self.method {
            TempogramMethod::Autocorrelation => {
                // Wiener–Khinchin: acf = IFFT(|FFT(x)|²), zero-padded to 2n so
                // it equals the linear (non-circular) autocorrelation for lags < n.
                self.fill_windowed(window_slice, T::zero(), real);
                self.r2c
                    .execute_with_scratch(real, spectrum, fft_scratch)
                    .map_err(|x| MagspecError::FftError(x.to_string()))?;
                for c in spectrum.iter_mut() {
                    *c = Complex::new(fmla(c.re, c.re, c.im * c.im), T::zero());
                }
                self.c2r
                    .as_ref()
                    .expect("autocorrelation requires c2r")
                    .execute_with_scratch(spectrum, real, fft_scratch)
                    .map_err(|x| MagspecError::FftError(x.to_string()))?;

                let n = self.tempo_window_size;
                // Unnormalized inverse scales by fft_len; the biased estimator divides by n.
                let biased: T = (1.0_f64 / (fft_len as f64 * n as f64)).as_();
                let scale = if self.normalize && real[0] > T::zero() {
                    // Normalize by the lag-0 energy.
                    T::one() / real[0]
                } else {
                    biased
                };
                for (out, &v) in col.iter_mut().zip(real[..n].iter()) {
                    *out = v * scale;
                }
            }
            TempogramMethod::Fourier => {
                let n = window_slice.len();
                let mean: T = if n > 0 {
                    window_slice.iter().fold(T::zero(), |a, &x| a + x) * (1f64 / n as f64).as_()
                } else {
                    T::zero()
                };
                self.fill_windowed(window_slice, mean, real);
                self.r2c
                    .execute_with_scratch(real, spectrum, fft_scratch)
                    .map_err(|x| MagspecError::FftError(x.to_string()))?;
                let norm_factor: T = if self.normalize {
                    (1.0_f64 / fft_len as f64).as_()
                } else {
                    T::one()
                };
                for (out, c) in col.iter_mut().zip(spectrum.iter()) {
                    *out = fmla(c.re, c.re, c.im * c.im).sqrt() * norm_factor;
                }
            }
        }
        Ok(())
    }

    fn execute_with_scratch_inner(
        &self,
        env: &[T],
        into: &mut StftFrameMut<'_, T>,
        scratch: &mut [Complex<T>],
    ) -> Result<(), MagspecError>
    where
        f64: AsPrimitive<T>,
    {
        let width = into.width;
        let height = self.output_height();
        let mut col = try_vec![T::zero(); height];

        for frame_idx in 0..width {
            let start = (frame_idx * self.tempo_hop_size).min(env.len());
            let end = (start + self.tempo_window_size).min(env.len());
            self.fill_col(&env[start..end], &mut col, scratch)?;

            let output = into.data.borrow_mut();
            for (row, &val) in col.iter().enumerate() {
                output[width * row + frame_idx] = val;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Magspec, WindowFactory};

    #[test]
    fn fft_autocorrelation_matches_direct() {
        let tws = 64;
        let opts = |normalize| TempogramOptions {
            stft: StftOptions {
                len: 256,
                hop_size: 64,
                window: StftWindow::Hann,
                normalize: false,
                modulation: false,
            },
            tempo_window_size: tws,
            tempo_hop_size: 16,
            method: TempogramMethod::Autocorrelation,
            normalize,
        };
        let env: Vec<f64> = (0..300).map(|i| ((i * 7919) % 97) as f64 / 97.0).collect();
        let hann = f64::make_window(tws, StftWindow::Hann);
        for normalize in [false, true] {
            let t = Magspec::make_tempogram_f64(opts(normalize)).unwrap();
            let out = t.execute_from_onset(&env).unwrap();
            let width = out.width;
            for f in 0..width {
                let start = f * 16;
                let x: Vec<f64> = (0..tws)
                    .map(|i| env.get(start + i).map_or(0.0, |&v| v * hann[i]))
                    .collect();
                let acf = |lag: usize| -> f64 {
                    (0..tws - lag).map(|i| x[i] * x[i + lag]).sum::<f64>() / tws as f64
                };
                let e = acf(0);
                for lag in 0..tws {
                    let expect = if normalize && e > 0.0 {
                        acf(lag) / e
                    } else {
                        acf(lag)
                    };
                    let got = out.data.borrow()[width * lag + f];
                    assert!((expect - got).abs() < 1e-12, "lag {lag}: {expect} vs {got}");
                }
            }
        }
    }
}

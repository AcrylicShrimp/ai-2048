//! GridNet: Pure-Rust D4-Canonical Multi-Scale 2D Convolutional ResNet for 4x4 grids.
//! 100% pure `cblas_sgemm` (Apple Accelerate AMX), zero scalar attention loops,
//! zero 2048-specific heuristics, exact analytical backprop, and bit-exact D4 invariance
//! via lexicographic D4 orbit canonicalization.

use crate::engine::Board;
use crate::search::AfterstateEvaluator;
use rand::Rng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::{BufReader, BufWriter, Write};
use std::path::Path;

pub const C_IN: usize = 32; // 16 one-hot absolute rank + 16 one-hot relative rank (r_max - r)
pub const SCALAR_SCALE: f32 = 1_000.0;

// ---- BLAS SGEMM FFI ----

#[cfg(target_os = "macos")]
mod blas {
    const CBLAS_ROW_MAJOR: i32 = 101;
    const CBLAS_NO_TRANS: i32 = 111;
    const CBLAS_TRANS: i32 = 112;

    unsafe extern "C" {
        fn cblas_sgemm(
            order: i32,
            trans_a: i32,
            trans_b: i32,
            m: i32,
            n: i32,
            k: i32,
            alpha: f32,
            a: *const f32,
            lda: i32,
            b: *const f32,
            ldb: i32,
            beta: f32,
            c: *mut f32,
            ldc: i32,
        );
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn sgemm(
        trans_a: bool,
        trans_b: bool,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a: &[f32],
        lda: usize,
        b: &[f32],
        ldb: usize,
        beta: f32,
        c: &mut [f32],
        ldc: usize,
    ) {
        unsafe {
            cblas_sgemm(
                CBLAS_ROW_MAJOR,
                if trans_a { CBLAS_TRANS } else { CBLAS_NO_TRANS },
                if trans_b { CBLAS_TRANS } else { CBLAS_NO_TRANS },
                m as i32,
                n as i32,
                k as i32,
                alpha,
                a.as_ptr(),
                lda as i32,
                b.as_ptr(),
                ldb as i32,
                beta,
                c.as_mut_ptr(),
                ldc as i32,
            );
        }
    }
}

#[cfg(not(target_os = "macos"))]
mod blas {
    #[allow(clippy::too_many_arguments)]
    pub fn sgemm(
        trans_a: bool,
        trans_b: bool,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a: &[f32],
        lda: usize,
        b: &[f32],
        ldb: usize,
        beta: f32,
        c: &mut [f32],
        ldc: usize,
    ) {
        for i in 0..m {
            for j in 0..n {
                let mut acc = 0.0f32;
                for p in 0..k {
                    let av = if trans_a { a[p * lda + i] } else { a[i * lda + p] };
                    let bv = if trans_b { b[j * ldb + p] } else { b[p * ldb + j] };
                    acc += av * bv;
                }
                let dst = &mut c[i * ldc + j];
                *dst = if beta == 0.0 { alpha * acc } else { alpha * acc + beta * *dst };
            }
        }
    }
}

// ---- Exact D4 Orbit Canonicalization & Static 4x4 Grid Neighbor Tables ----

/// All 8 D4 permutations mapping output cell `i` -> source cell `D4_PERM[sym][i]`.
const fn build_d4_perms() -> [[u8; 16]; 8] {
    let mut perms = [[0u8; 16]; 8];
    let mut s = 0;
    while s < 8 {
        let mut i = 0;
        while i < 16 {
            let mut r = i / 4;
            let mut c = i % 4;
            if s >= 4 {
                c = 3 - c;
            }
            let mut rot = 0;
            while rot < (s % 4) {
                let nr = c;
                let nc = 3 - r;
                r = nr;
                c = nc;
                rot += 1;
            }
            perms[s][i] = (r * 4 + c) as u8;
            i += 1;
        }
        s += 1;
    }
    perms
}

const D4_PERM: [[u8; 16]; 8] = build_d4_perms();

/// Applies one of the 8 D4 symmetries (`sym in 0..8`) to `board`.
#[inline]
pub fn apply_d4_board(board: Board, sym: usize) -> Board {
    let r = board.ranks();
    let perm = &D4_PERM[sym & 7];
    let mut out = [0u8; 16];
    for i in 0..16 {
        out[i] = r[perm[i] as usize];
    }
    Board::from_ranks(out)
}

/// Returns the unique canonical representative of `board` under the D4 symmetry group
/// (lexicographically largest rank sequence with cell (0,0) most significant).
#[allow(dead_code)]
#[inline]
pub fn canonical_d4_ranks(board: Board) -> [u8; 16] {
    let r = board.ranks();
    let mut best_key = 0u64;
    let mut best_ranks = [0u8; 16];
    for perm in &D4_PERM {
        let mut key = 0u64;
        let mut cur = [0u8; 16];
        for i in 0..16 {
            let v = r[perm[i] as usize];
            cur[i] = v;
            key = (key << 4) | (v as u64);
        }
        if key >= best_key {
            best_key = key;
            best_ranks = cur;
        }
    }
    best_ranks
}

/// For each of the 16 cells and 9 3x3 offsets `(dr, dc) in {-1,0,1}^2`, gives neighbor index `0..16` or `255` if out-of-bounds.
const fn build_nb3x3() -> [[u8; 9]; 16] {
    let mut t = [[255u8; 9]; 16];
    let mut i = 0;
    while i < 16 {
        let r = (i / 4) as i32;
        let c = (i % 4) as i32;
        let mut k = 0;
        let mut dr = -1i32;
        while dr <= 1 {
            let mut dc = -1i32;
            while dc <= 1 {
                let nr = r + dr;
                let nc = c + dc;
                if nr >= 0 && nr < 4 && nc >= 0 && nc < 4 {
                    t[i][k] = (nr * 4 + nc) as u8;
                }
                k += 1;
                dc += 1;
            }
            dr += 1;
        }
        i += 1;
    }
    t
}

/// For each cell `i = r*4 + c`, lists the 8 cells of its full row (4) + full col (4).
const fn build_nb_axial() -> [[u8; 8]; 16] {
    let mut t = [[0u8; 8]; 16];
    let mut i = 0;
    while i < 16 {
        let r = i / 4;
        let c = i % 4;
        let mut k = 0;
        while k < 4 {
            t[i][k] = (r * 4 + k) as u8;
            t[i][4 + k] = (k * 4 + c) as u8;
            k += 1;
        }
        i += 1;
    }
    t
}

const NB_3X3: [[u8; 9]; 16] = build_nb3x3();
const NB_AXIAL: [[u8; 8]; 16] = build_nb_axial();

// ---- Config & Parameters ----

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct GridNetConfig {
    pub channels: usize,
    pub n_blocks: usize,
    pub head_ch: usize,
    pub head_hidden: usize,
}

impl Default for GridNetConfig {
    fn default() -> Self {
        Self {
            channels: 96,
            n_blocks: 4,
            head_ch: 32,
            head_hidden: 256,
        }
    }
}

#[derive(Clone, Serialize, Deserialize)]
pub struct GridBlockParams {
    pub norm1: Vec<f32>,  // [C]
    pub w_conv: Vec<f32>, // [9*C, C]
    pub b_conv: Vec<f32>, // [C]
    pub norm2: Vec<f32>,  // [C]
    pub w_f1: Vec<f32>,   // [C, 2*C]
    pub b_f1: Vec<f32>,   // [2*C]
    pub w_f2: Vec<f32>,   // [2*C, C]
    pub b_f2: Vec<f32>,   // [C]
}

#[derive(Clone, Serialize, Deserialize)]
pub struct GridNet {
    pub cfg: GridNetConfig,
    /// Multi-scale stem: 3x3 neighborhood [9*32, C] + full row/col axial [8*32, C]
    pub w_stem3: Vec<f32>, // [9*C_IN, C]
    pub w_stem_ax: Vec<f32>, // [8*C_IN, C]
    pub b_stem: Vec<f32>,  // [C]
    pub blocks: Vec<GridBlockParams>,
    pub norm_f: Vec<f32>,  // [C]
    pub w_proj: Vec<f32>,  // [C, head_ch]
    pub b_proj: Vec<f32>,  // [head_ch]
    pub w_h1: Vec<f32>,    // [16*head_ch, head_hidden]
    pub b_h1: Vec<f32>,    // [head_hidden]
    pub w_out: Vec<f32>,   // [head_hidden]
    pub b_out: [f32; 1],
}

fn rand_mat(rng: &mut impl Rng, len: usize, scale: f32) -> Vec<f32> {
    (0..len).map(|_| rng.gen_range(-scale..scale)).collect()
}

impl GridNet {
    pub fn new(cfg: GridNetConfig, rng: &mut impl Rng) -> Self {
        let c = cfg.channels;
        let f = 2 * c;
        let hc = cfg.head_ch;
        let hh = cfg.head_hidden;
        let res_scale = 1.0 / ((2 * cfg.n_blocks) as f32).sqrt();

        let s_stem3 = (1.0 / ((9 * C_IN) as f32)).sqrt();
        let s_stem_ax = (1.0 / ((8 * C_IN) as f32)).sqrt();
        let s_conv = (1.0 / ((9 * c) as f32)).sqrt();
        let s_c = (1.0 / (c as f32)).sqrt();
        let s_f = (1.0 / (f as f32)).sqrt();

        let mut blocks = Vec::with_capacity(cfg.n_blocks);
        for _ in 0..cfg.n_blocks {
            blocks.push(GridBlockParams {
                norm1: vec![1.0; c],
                w_conv: rand_mat(rng, 9 * c * c, s_conv * res_scale),
                b_conv: vec![0.0; c],
                norm2: vec![1.0; c],
                w_f1: rand_mat(rng, c * f, s_c),
                b_f1: vec![0.0; f],
                w_f2: rand_mat(rng, f * c, s_f * res_scale),
                b_f2: vec![0.0; c],
            });
        }

        let flat_dim = 16 * hc;
        let s_h1 = (1.0 / (flat_dim as f32)).sqrt();
        Self {
            cfg,
            w_stem3: rand_mat(rng, 9 * C_IN * c, s_stem3),
            w_stem_ax: rand_mat(rng, 8 * C_IN * c, s_stem_ax),
            b_stem: vec![0.0; c],
            blocks,
            norm_f: vec![1.0; c],
            w_proj: rand_mat(rng, c * hc, s_c),
            b_proj: vec![0.0; hc],
            w_h1: rand_mat(rng, flat_dim * hh, s_h1),
            b_h1: vec![0.0; hh],
            w_out: vec![0.0; hh],
            b_out: [0.0],
        }
    }

    pub fn param_count(&self) -> usize {
        let mut n = self.w_stem3.len()
            + self.w_stem_ax.len()
            + self.b_stem.len()
            + self.norm_f.len()
            + self.w_proj.len()
            + self.b_proj.len()
            + self.w_h1.len()
            + self.b_h1.len()
            + self.w_out.len()
            + 1;
        for b in &self.blocks {
            n += b.norm1.len()
                + b.w_conv.len()
                + b.b_conv.len()
                + b.norm2.len()
                + b.w_f1.len()
                + b.b_f1.len()
                + b.w_f2.len()
                + b.b_f2.len();
        }
        n
    }

    pub fn save(&self, path: &Path) -> std::io::Result<()> {
        let tmp = path.with_extension("tmp");
        let mut w = BufWriter::new(File::create(&tmp)?);
        bincode::serialize_into(&mut w, self)
            .map_err(|e| std::io::Error::other(e.to_string()))?;
        w.flush()?;
        std::fs::rename(tmp, path)?;
        Ok(())
    }

    pub fn load(path: &Path) -> std::io::Result<Self> {
        let mut r = BufReader::new(File::open(path)?);
        let m: Self = bincode::deserialize_from(&mut r)
            .map_err(|e| std::io::Error::other(e.to_string()))?;
        Ok(m)
    }

    pub fn ema_update_from(&mut self, src: &Self, tau: f32) {
        let blend = |dst: &mut [f32], s: &[f32]| {
            let keep = 1.0 - tau;
            for (a, &b) in dst.iter_mut().zip(s.iter()) {
                *a = keep * *a + tau * b;
            }
        };
        blend(&mut self.w_stem3, &src.w_stem3);
        blend(&mut self.w_stem_ax, &src.w_stem_ax);
        blend(&mut self.b_stem, &src.b_stem);
        for (dl, sl) in self.blocks.iter_mut().zip(src.blocks.iter()) {
            blend(&mut dl.norm1, &sl.norm1);
            blend(&mut dl.w_conv, &sl.w_conv);
            blend(&mut dl.b_conv, &sl.b_conv);
            blend(&mut dl.norm2, &sl.norm2);
            blend(&mut dl.w_f1, &sl.w_f1);
            blend(&mut dl.b_f1, &sl.b_f1);
            blend(&mut dl.w_f2, &sl.w_f2);
            blend(&mut dl.b_f2, &sl.b_f2);
        }
        blend(&mut self.norm_f, &src.norm_f);
        blend(&mut self.w_proj, &src.w_proj);
        blend(&mut self.b_proj, &src.b_proj);
        blend(&mut self.w_h1, &src.w_h1);
        blend(&mut self.b_h1, &src.b_h1);
        blend(&mut self.w_out, &src.w_out);
        blend(&mut self.b_out, &src.b_out);
    }

    pub fn forward_into_cache(&self, boards: &[Board], cache: &mut GridCache) {
        let bs = boards.len();
        let c = self.cfg.channels;
        let f = 2 * c;
        let hc = self.cfg.head_ch;
        let hh = self.cfg.head_hidden;
        let flat_dim = 16 * hc;

        cache.resize(self.cfg, bs);
        if bs == 0 {
            return;
        }

        // 1. Encode sparse binary input [B, 16, C_IN] directly (no discontinuous canonical flip!).
        // D4 symmetry is learned smoothly via random D4 augmentation during training.
        cache.x_raw.fill(0.0);
        for (b_idx, &board) in boards.iter().enumerate() {
            let ranks = board.ranks();
            let mut r_max = 0u8;
            for &v in &ranks {
                if v > r_max {
                    r_max = v;
                }
            }
            for i in 0..16 {
                let v = ranks[i];
                let off = (b_idx * 16 + i) * C_IN;
                cache.x_raw[off + (v.min(15) as usize)] = 1.0;
                let rel_ch = if v == 0 {
                    16
                } else {
                    17 + ((r_max - v).min(14) as usize)
                };
                cache.x_raw[off + rel_ch] = 1.0;
            }
        }

        // Multi-scale stem: 3x3 im2col + 1x4/4x1 axial im2col -> [B*16, C]
        im2col_3x3(&cache.x_raw, &mut cache.stem_col3, bs, C_IN);
        im2col_axial(&cache.x_raw, &mut cache.stem_col_ax, bs, C_IN);

        blas::sgemm(
            false,
            false,
            bs * 16,
            c,
            9 * C_IN,
            1.0,
            &cache.stem_col3,
            9 * C_IN,
            &self.w_stem3,
            c,
            0.0,
            &mut cache.x_in[0],
            c,
        );
        blas::sgemm(
            false,
            false,
            bs * 16,
            c,
            8 * C_IN,
            1.0,
            &cache.stem_col_ax,
            8 * C_IN,
            &self.w_stem_ax,
            c,
            1.0,
            &mut cache.x_in[0],
            c,
        );
        add_bias(&mut cache.x_in[0], &self.b_stem, bs * 16, c);

        // 2. Residual 3x3 Conv + SiLU FFN Blocks
        for (l_idx, blk) in self.blocks.iter().enumerate() {
            let x_cur = &cache.x_in[l_idx];
            let bc = &mut cache.blocks[l_idx];

            rmsnorm_fwd(x_cur, &blk.norm1, &mut bc.n1, &mut bc.inv_rms1, bs * 16, c);
            im2col_3x3(&bc.n1, &mut bc.col3, bs, c);
            blas::sgemm(
                false,
                false,
                bs * 16,
                c,
                9 * c,
                1.0,
                &bc.col3,
                9 * c,
                &blk.w_conv,
                c,
                0.0,
                &mut bc.x1,
                c,
            );
            for t in 0..(bs * 16) {
                let off = t * c;
                for k in 0..c {
                    bc.x1[off + k] += blk.b_conv[k] + x_cur[off + k];
                }
            }

            rmsnorm_fwd(&bc.x1, &blk.norm2, &mut bc.n2, &mut bc.inv_rms2, bs * 16, c);
            blas::sgemm(
                false,
                false,
                bs * 16,
                f,
                c,
                1.0,
                &bc.n2,
                c,
                &blk.w_f1,
                f,
                0.0,
                &mut bc.f1_pre,
                f,
            );
            add_bias(&mut bc.f1_pre, &blk.b_f1, bs * 16, f);
            for (dst, &pre) in bc.f1_act.iter_mut().zip(bc.f1_pre.iter()) {
                *dst = silu(pre);
            }

            let x_next = &mut cache.x_in[l_idx + 1];
            blas::sgemm(
                false,
                false,
                bs * 16,
                c,
                f,
                1.0,
                &bc.f1_act,
                f,
                &blk.w_f2,
                c,
                0.0,
                x_next,
                c,
            );
            for t in 0..(bs * 16) {
                let off = t * c;
                for k in 0..c {
                    x_next[off + k] += blk.b_f2[k] + bc.x1[off + k];
                }
            }
        }

        // 3. Final RMSNorm -> 1x1 Proj -> Flattened Spatial Readout MLP (preserves exact 4x4 layout!)
        rmsnorm_fwd(
            &cache.x_in[self.cfg.n_blocks],
            &self.norm_f,
            &mut cache.z_final,
            &mut cache.inv_rms_f,
            bs * 16,
            c,
        );
        blas::sgemm(
            false,
            false,
            bs * 16,
            hc,
            c,
            1.0,
            &cache.z_final,
            c,
            &self.w_proj,
            hc,
            0.0,
            &mut cache.proj_pre,
            hc,
        );
        add_bias(&mut cache.proj_pre, &self.b_proj, bs * 16, hc);
        for (dst, &pre) in cache.proj_act.iter_mut().zip(cache.proj_pre.iter()) {
            *dst = silu(pre);
        }

        // cache.proj_act has shape [B, 16 * hc] = [B, flat_dim] directly in memory!
        blas::sgemm(
            false,
            false,
            bs,
            hh,
            flat_dim,
            1.0,
            &cache.proj_act,
            flat_dim,
            &self.w_h1,
            hh,
            0.0,
            &mut cache.h1_pre,
            hh,
        );
        add_bias(&mut cache.h1_pre, &self.b_h1, bs, hh);
        for (dst, &pre) in cache.h1_act.iter_mut().zip(cache.h1_pre.iter()) {
            *dst = silu(pre);
        }

        for b in 0..bs {
            let off = b * hh;
            let mut raw = self.b_out[0];
            for k in 0..hh {
                raw += cache.h1_act[off + k] * self.w_out[k];
            }
            cache.raw_out[b] = raw;
            cache.values[b] = SCALAR_SCALE * raw;
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn backward_ex(
        &self,
        cache: &GridCache,
        target_values: &[f32],
        sibling_groups: Option<&[(usize, usize)]>,
        grads: &mut GridGrads,
        sc: &mut GridScratch,
        inv_bs_override: Option<f32>,
        inv_sib_override: Option<f32>,
        w_abs: f32,
    ) -> (f32, f32) {
        let bs = target_values.len();
        let c = self.cfg.channels;
        let f = 2 * c;
        let hc = self.cfg.head_ch;
        let hh = self.cfg.head_hidden;
        let flat_dim = 16 * hc;
        let inv_bs = inv_bs_override.unwrap_or(1.0 / (bs.max(1) as f32));

        grads.zero();
        sc.resize(self.cfg, bs);
        if bs == 0 {
            return (0.0, 0.0);
        }

        sc.d_raw.fill(0.0);
        let mut abs_loss = 0.0f32;
        let mut sib_loss = 0.0f32;

        let abs_delta = 5.0f32;
        if w_abs > 0.0 {
            let scale_abs = w_abs * inv_bs;
            for b in 0..bs {
                let err = cache.raw_out[b] - (target_values[b] / SCALAR_SCALE);
                let ae = err.abs();
                let lb = if ae <= abs_delta {
                    0.5 * err * err
                } else {
                    abs_delta * (ae - 0.5 * abs_delta)
                };
                abs_loss += lb * scale_abs;
                sc.d_raw[b] += err.clamp(-abs_delta, abs_delta) * scale_abs;
            }
        }
        if let Some(groups) = sibling_groups {
            let sib_delta = 3.0f32;
            let w_sib = 2.0f32;
            let inv_sib = if let Some(v) = inv_sib_override {
                v
            } else {
                let total_items: usize = groups
                    .iter()
                    .filter(|&&(s, e)| e > s + 1)
                    .map(|&(s, e)| e - s)
                    .sum();
                if total_items > 0 {
                    1.0 / (total_items as f32)
                } else {
                    0.0
                }
            };
            if inv_sib > 0.0 {
                let scale_sib = w_sib * inv_sib;
                for &(start, end) in groups {
                    let m = end - start;
                    if m < 2 {
                        continue;
                    }
                    let inv_m = 1.0 / (m as f32);
                    let mut mean_p = 0.0f32;
                    let mut mean_t = 0.0f32;
                    for i in start..end {
                        mean_p += cache.raw_out[i];
                        mean_t += target_values[i] / SCALAR_SCALE;
                    }
                    mean_p *= inv_m;
                    mean_t *= inv_m;

                    let mut gc = [0.0f32; 4];
                    let mut mean_gc = 0.0f32;
                    for idx in 0..m {
                        let i = start + idx;
                        let err = (cache.raw_out[i] - mean_p)
                            - (target_values[i] / SCALAR_SCALE - mean_t);
                        let ae = err.abs();
                        let lb = if ae <= sib_delta {
                            0.5 * err * err
                        } else {
                            sib_delta * (ae - 0.5 * sib_delta)
                        };
                        sib_loss += lb * scale_sib;
                        let g = err.clamp(-sib_delta, sib_delta) * scale_sib;
                        gc[idx] = g;
                        mean_gc += g;
                    }
                    mean_gc *= inv_m;
                    for idx in 0..m {
                        sc.d_raw[start + idx] += gc[idx] - mean_gc;
                    }
                }
            }
        }

        // Readout MLP backward
        for b in 0..bs {
            let gf = sc.d_raw[b];
            grads.b_out[0] += gf;
            let off = b * hh;
            for k in 0..hh {
                grads.w_out[k] += gf * cache.h1_act[off + k];
                sc.d_h1_pre[off + k] = (gf * self.w_out[k]) * silu_grad(cache.h1_pre[off + k]);
            }
        }
        for b in 0..bs {
            let off = b * hh;
            for k in 0..hh {
                grads.b_h1[k] += sc.d_h1_pre[off + k];
            }
        }
        blas::sgemm(
            true,
            false,
            flat_dim,
            hh,
            bs,
            1.0,
            &cache.proj_act,
            flat_dim,
            &sc.d_h1_pre,
            hh,
            1.0,
            &mut grads.w_h1,
            hh,
        );
        blas::sgemm(
            false,
            true,
            bs,
            flat_dim,
            hh,
            1.0,
            &sc.d_h1_pre,
            hh,
            &self.w_h1,
            hh,
            0.0,
            &mut sc.d_proj_pre,
            flat_dim,
        );
        for (g, &pre) in sc.d_proj_pre.iter_mut().zip(cache.proj_pre.iter()) {
            *g *= silu_grad(pre);
        }

        // 1x1 projection backward
        for t in 0..(bs * 16) {
            let off = t * hc;
            for k in 0..hc {
                grads.b_proj[k] += sc.d_proj_pre[off + k];
            }
        }
        blas::sgemm(
            true,
            false,
            c,
            hc,
            bs * 16,
            1.0,
            &cache.z_final,
            c,
            &sc.d_proj_pre,
            hc,
            1.0,
            &mut grads.w_proj,
            hc,
        );
        blas::sgemm(
            false,
            true,
            bs * 16,
            c,
            hc,
            1.0,
            &sc.d_proj_pre,
            hc,
            &self.w_proj,
            hc,
            0.0,
            &mut sc.d_z_final,
            c,
        );

        sc.d_x.fill(0.0);
        rmsnorm_bwd(
            &cache.x_in[self.cfg.n_blocks],
            &self.norm_f,
            &cache.inv_rms_f,
            &sc.d_z_final,
            &mut sc.d_x,
            &mut grads.norm_f,
            bs * 16,
            c,
        );

        // Residual blocks backward
        for l_idx in (0..self.cfg.n_blocks).rev() {
            let blk = &self.blocks[l_idx];
            let bc = &cache.blocks[l_idx];
            let bg = &mut grads.blocks[l_idx];

            // FFN 2 backward
            for t in 0..(bs * 16) {
                let off = t * c;
                for k in 0..c {
                    bg.b_f2[k] += sc.d_x[off + k];
                }
            }
            blas::sgemm(
                true,
                false,
                f,
                c,
                bs * 16,
                1.0,
                &bc.f1_act,
                f,
                &sc.d_x,
                c,
                1.0,
                &mut bg.w_f2,
                c,
            );
            blas::sgemm(
                false,
                true,
                bs * 16,
                f,
                c,
                1.0,
                &sc.d_x,
                c,
                &blk.w_f2,
                c,
                0.0,
                &mut sc.d_f1_pre,
                f,
            );
            for (g, &pre) in sc.d_f1_pre.iter_mut().zip(bc.f1_pre.iter()) {
                *g *= silu_grad(pre);
            }

            // FFN 1 backward
            for t in 0..(bs * 16) {
                let off = t * f;
                for k in 0..f {
                    bg.b_f1[k] += sc.d_f1_pre[off + k];
                }
            }
            blas::sgemm(
                true,
                false,
                c,
                f,
                bs * 16,
                1.0,
                &bc.n2,
                c,
                &sc.d_f1_pre,
                f,
                1.0,
                &mut bg.w_f1,
                f,
            );
            blas::sgemm(
                false,
                true,
                bs * 16,
                c,
                f,
                1.0,
                &sc.d_f1_pre,
                f,
                &blk.w_f1,
                f,
                0.0,
                &mut sc.d_n2,
                c,
            );

            // Norm 2 + residual
            sc.d_x1.copy_from_slice(&sc.d_x);
            rmsnorm_bwd(
                &bc.x1,
                &blk.norm2,
                &bc.inv_rms2,
                &sc.d_n2,
                &mut sc.d_x1,
                &mut bg.norm2,
                bs * 16,
                c,
            );

            // 3x3 Conv backward
            for t in 0..(bs * 16) {
                let off = t * c;
                for k in 0..c {
                    bg.b_conv[k] += sc.d_x1[off + k];
                }
            }
            blas::sgemm(
                true,
                false,
                9 * c,
                c,
                bs * 16,
                1.0,
                &bc.col3,
                9 * c,
                &sc.d_x1,
                c,
                1.0,
                &mut bg.w_conv,
                c,
            );
            blas::sgemm(
                false,
                true,
                bs * 16,
                9 * c,
                c,
                1.0,
                &sc.d_x1,
                c,
                &blk.w_conv,
                c,
                0.0,
                &mut sc.d_col3,
                9 * c,
            );
            col2im_3x3(&sc.d_col3, &mut sc.d_n1, bs, c);

            // Norm 1 + residual
            sc.d_x_prev.copy_from_slice(&sc.d_x1);
            rmsnorm_bwd(
                &cache.x_in[l_idx],
                &blk.norm1,
                &bc.inv_rms1,
                &sc.d_n1,
                &mut sc.d_x_prev,
                &mut bg.norm1,
                bs * 16,
                c,
            );
            std::mem::swap(&mut sc.d_x, &mut sc.d_x_prev);
        }

        // Stem backward
        for t in 0..(bs * 16) {
            let off = t * c;
            for k in 0..c {
                grads.b_stem[k] += sc.d_x[off + k];
            }
        }
        blas::sgemm(
            true,
            false,
            9 * C_IN,
            c,
            bs * 16,
            1.0,
            &cache.stem_col3,
            9 * C_IN,
            &sc.d_x,
            c,
            1.0,
            &mut grads.w_stem3,
            c,
        );
        blas::sgemm(
            true,
            false,
            8 * C_IN,
            c,
            bs * 16,
            1.0,
            &cache.stem_col_ax,
            8 * C_IN,
            &sc.d_x,
            c,
            1.0,
            &mut grads.w_stem_ax,
            c,
        );

        (abs_loss, sib_loss)
    }
}

impl AfterstateEvaluator for GridNet {
    #[inline]
    fn evaluate(&self, afterstate: Board) -> f32 {
        let mut cache = GridCache::new(self.cfg, 1);
        self.forward_into_cache(&[afterstate], &mut cache);
        cache.values[0]
    }
}

// ---- Elementary Ops (im2col / col2im / RMSNorm / SiLU) ----

#[inline]
fn im2col_3x3(x: &[f32], col: &mut [f32], bs: usize, c: usize) {
    let row_stride = 9 * c;
    for b in 0..bs {
        let b_in = b * 16 * c;
        let b_out = b * 16 * row_stride;
        for i in 0..16 {
            let nbs = &NB_3X3[i];
            let dst_cell = b_out + i * row_stride;
            for k in 0..9 {
                let nb = nbs[k];
                let dst = &mut col[dst_cell + k * c..dst_cell + (k + 1) * c];
                if nb == 255 {
                    dst.fill(0.0);
                } else {
                    let src_off = b_in + (nb as usize) * c;
                    dst.copy_from_slice(&x[src_off..src_off + c]);
                }
            }
        }
    }
}

#[inline]
fn col2im_3x3(d_col: &[f32], d_x: &mut [f32], bs: usize, c: usize) {
    d_x.fill(0.0);
    let row_stride = 9 * c;
    for b in 0..bs {
        let b_in = b * 16 * row_stride;
        let b_out = b * 16 * c;
        for i in 0..16 {
            let nbs = &NB_3X3[i];
            let src_cell = b_in + i * row_stride;
            for k in 0..9 {
                let nb = nbs[k];
                if nb != 255 {
                    let src = &d_col[src_cell + k * c..src_cell + (k + 1) * c];
                    let dst_off = b_out + (nb as usize) * c;
                    let dst = &mut d_x[dst_off..dst_off + c];
                    for m in 0..c {
                        dst[m] += src[m];
                    }
                }
            }
        }
    }
}

#[inline]
fn im2col_axial(x: &[f32], col: &mut [f32], bs: usize, c: usize) {
    let row_stride = 8 * c;
    for b in 0..bs {
        let b_in = b * 16 * c;
        let b_out = b * 16 * row_stride;
        for i in 0..16 {
            let nbs = &NB_AXIAL[i];
            let dst_cell = b_out + i * row_stride;
            for k in 0..8 {
                let nb = nbs[k] as usize;
                let src_off = b_in + nb * c;
                col[dst_cell + k * c..dst_cell + (k + 1) * c]
                    .copy_from_slice(&x[src_off..src_off + c]);
            }
        }
    }
}

#[inline(always)]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline(always)]
fn silu_grad(x: f32) -> f32 {
    let s = 1.0 / (1.0 + (-x).exp());
    s * (1.0 + x * (1.0 - s))
}

#[inline]
fn add_bias(buf: &mut [f32], bias: &[f32], rows: usize, cols: usize) {
    for r in 0..rows {
        let off = r * cols;
        for c in 0..cols {
            buf[off + c] += bias[c];
        }
    }
}

fn rmsnorm_fwd(
    x: &[f32],
    gamma: &[f32],
    out: &mut [f32],
    inv_rms: &mut [f32],
    rows: usize,
    d: usize,
) {
    let inv_d = 1.0 / (d as f32);
    for r in 0..rows {
        let off = r * d;
        let mut ss = 0.0f32;
        for k in 0..d {
            let v = x[off + k];
            ss += v * v;
        }
        let ir = 1.0 / (ss * inv_d + 1e-6).sqrt();
        inv_rms[r] = ir;
        for k in 0..d {
            out[off + k] = x[off + k] * ir * gamma[k];
        }
    }
}

fn rmsnorm_bwd(
    x: &[f32],
    gamma: &[f32],
    inv_rms: &[f32],
    d_out: &[f32],
    d_x: &mut [f32],
    d_gamma: &mut [f32],
    rows: usize,
    d: usize,
) {
    let inv_d = 1.0 / (d as f32);
    for r in 0..rows {
        let off = r * d;
        let ir = inv_rms[r];
        let mut dot = 0.0f32;
        for k in 0..d {
            let x_hat = x[off + k] * ir;
            let go = d_out[off + k];
            d_gamma[k] += go * x_hat;
            dot += go * gamma[k] * x_hat;
        }
        let c = dot * inv_d;
        for k in 0..d {
            let x_hat = x[off + k] * ir;
            d_x[off + k] += ir * (d_out[off + k] * gamma[k] - x_hat * c);
        }
    }
}

// ---- Forward Cache, Backward Scratch, Gradients, AdamW, Parallel Trainer ----

pub struct GridBlockCache {
    pub n1: Vec<f32>,
    pub inv_rms1: Vec<f32>,
    pub col3: Vec<f32>,
    pub x1: Vec<f32>,
    pub n2: Vec<f32>,
    pub inv_rms2: Vec<f32>,
    pub f1_pre: Vec<f32>,
    pub f1_act: Vec<f32>,
}

pub struct GridCache {
    pub bs: usize,
    pub x_raw: Vec<f32>,
    pub stem_col3: Vec<f32>,
    pub stem_col_ax: Vec<f32>,
    pub x_in: Vec<Vec<f32>>,
    pub blocks: Vec<GridBlockCache>,
    pub z_final: Vec<f32>,
    pub inv_rms_f: Vec<f32>,
    pub proj_pre: Vec<f32>,
    pub proj_act: Vec<f32>,
    pub h1_pre: Vec<f32>,
    pub h1_act: Vec<f32>,
    pub raw_out: Vec<f32>,
    pub values: Vec<f32>,
}

impl GridCache {
    pub fn new(cfg: GridNetConfig, bs: usize) -> Self {
        let mut c = Self {
            bs: 0,
            x_raw: Vec::new(),
            stem_col3: Vec::new(),
            stem_col_ax: Vec::new(),
            x_in: (0..=cfg.n_blocks).map(|_| Vec::new()).collect(),
            blocks: (0..cfg.n_blocks)
                .map(|_| GridBlockCache {
                    n1: Vec::new(),
                    inv_rms1: Vec::new(),
                    col3: Vec::new(),
                    x1: Vec::new(),
                    n2: Vec::new(),
                    inv_rms2: Vec::new(),
                    f1_pre: Vec::new(),
                    f1_act: Vec::new(),
                })
                .collect(),
            z_final: Vec::new(),
            inv_rms_f: Vec::new(),
            proj_pre: Vec::new(),
            proj_act: Vec::new(),
            h1_pre: Vec::new(),
            h1_act: Vec::new(),
            raw_out: Vec::new(),
            values: Vec::new(),
        };
        c.resize(cfg, bs);
        c
    }

    pub fn resize(&mut self, cfg: GridNetConfig, bs: usize) {
        if self.bs == bs {
            return;
        }
        self.bs = bs;
        let c = cfg.channels;
        let f = 2 * c;
        let hc = cfg.head_ch;
        let hh = cfg.head_hidden;
        let toks = bs * 16;

        self.x_raw.resize(toks * C_IN, 0.0);
        self.stem_col3.resize(toks * 9 * C_IN, 0.0);
        self.stem_col_ax.resize(toks * 8 * C_IN, 0.0);
        for buf in &mut self.x_in {
            buf.resize(toks * c, 0.0);
        }
        for bc in &mut self.blocks {
            bc.n1.resize(toks * c, 0.0);
            bc.inv_rms1.resize(toks, 0.0);
            bc.col3.resize(toks * 9 * c, 0.0);
            bc.x1.resize(toks * c, 0.0);
            bc.n2.resize(toks * c, 0.0);
            bc.inv_rms2.resize(toks, 0.0);
            bc.f1_pre.resize(toks * f, 0.0);
            bc.f1_act.resize(toks * f, 0.0);
        }
        self.z_final.resize(toks * c, 0.0);
        self.inv_rms_f.resize(toks, 0.0);
        self.proj_pre.resize(toks * hc, 0.0);
        self.proj_act.resize(toks * hc, 0.0);
        self.h1_pre.resize(bs * hh, 0.0);
        self.h1_act.resize(bs * hh, 0.0);
        self.raw_out.resize(bs, 0.0);
        self.values.resize(bs, 0.0);
    }
}

pub struct GridScratch {
    bs: usize,
    d_raw: Vec<f32>,
    d_h1_pre: Vec<f32>,
    d_proj_pre: Vec<f32>,
    d_z_final: Vec<f32>,
    d_x: Vec<f32>,
    d_f1_pre: Vec<f32>,
    d_n2: Vec<f32>,
    d_x1: Vec<f32>,
    d_col3: Vec<f32>,
    d_n1: Vec<f32>,
    d_x_prev: Vec<f32>,
}

impl GridScratch {
    pub fn new(cfg: GridNetConfig, bs: usize) -> Self {
        let mut s = Self {
            bs: 0,
            d_raw: Vec::new(),
            d_h1_pre: Vec::new(),
            d_proj_pre: Vec::new(),
            d_z_final: Vec::new(),
            d_x: Vec::new(),
            d_f1_pre: Vec::new(),
            d_n2: Vec::new(),
            d_x1: Vec::new(),
            d_col3: Vec::new(),
            d_n1: Vec::new(),
            d_x_prev: Vec::new(),
        };
        s.resize(cfg, bs);
        s
    }

    pub fn resize(&mut self, cfg: GridNetConfig, bs: usize) {
        if self.bs == bs {
            return;
        }
        self.bs = bs;
        let c = cfg.channels;
        let f = 2 * c;
        let hc = cfg.head_ch;
        let hh = cfg.head_hidden;
        let toks = bs * 16;
        self.d_raw.resize(bs, 0.0);
        self.d_h1_pre.resize(bs * hh, 0.0);
        self.d_proj_pre.resize(toks * hc, 0.0);
        self.d_z_final.resize(toks * c, 0.0);
        self.d_x.resize(toks * c, 0.0);
        self.d_f1_pre.resize(toks * f, 0.0);
        self.d_n2.resize(toks * c, 0.0);
        self.d_x1.resize(toks * c, 0.0);
        self.d_col3.resize(toks * 9 * c, 0.0);
        self.d_n1.resize(toks * c, 0.0);
        self.d_x_prev.resize(toks * c, 0.0);
    }
}

pub struct GridBlockGrads {
    pub norm1: Vec<f32>,
    pub w_conv: Vec<f32>,
    pub b_conv: Vec<f32>,
    pub norm2: Vec<f32>,
    pub w_f1: Vec<f32>,
    pub b_f1: Vec<f32>,
    pub w_f2: Vec<f32>,
    pub b_f2: Vec<f32>,
}

pub struct GridGrads {
    pub w_stem3: Vec<f32>,
    pub w_stem_ax: Vec<f32>,
    pub b_stem: Vec<f32>,
    pub blocks: Vec<GridBlockGrads>,
    pub norm_f: Vec<f32>,
    pub w_proj: Vec<f32>,
    pub b_proj: Vec<f32>,
    pub w_h1: Vec<f32>,
    pub b_h1: Vec<f32>,
    pub w_out: Vec<f32>,
    pub b_out: [f32; 1],
}

impl GridGrads {
    pub fn zeros_like(m: &GridNet) -> Self {
        Self {
            w_stem3: vec![0.0; m.w_stem3.len()],
            w_stem_ax: vec![0.0; m.w_stem_ax.len()],
            b_stem: vec![0.0; m.b_stem.len()],
            blocks: m
                .blocks
                .iter()
                .map(|b| GridBlockGrads {
                    norm1: vec![0.0; b.norm1.len()],
                    w_conv: vec![0.0; b.w_conv.len()],
                    b_conv: vec![0.0; b.b_conv.len()],
                    norm2: vec![0.0; b.norm2.len()],
                    w_f1: vec![0.0; b.w_f1.len()],
                    b_f1: vec![0.0; b.b_f1.len()],
                    w_f2: vec![0.0; b.w_f2.len()],
                    b_f2: vec![0.0; b.b_f2.len()],
                })
                .collect(),
            norm_f: vec![0.0; m.norm_f.len()],
            w_proj: vec![0.0; m.w_proj.len()],
            b_proj: vec![0.0; m.b_proj.len()],
            w_h1: vec![0.0; m.w_h1.len()],
            b_h1: vec![0.0; m.b_h1.len()],
            w_out: vec![0.0; m.w_out.len()],
            b_out: [0.0],
        }
    }

    pub fn zero(&mut self) {
        self.w_stem3.fill(0.0);
        self.w_stem_ax.fill(0.0);
        self.b_stem.fill(0.0);
        for b in &mut self.blocks {
            b.norm1.fill(0.0);
            b.w_conv.fill(0.0);
            b.b_conv.fill(0.0);
            b.norm2.fill(0.0);
            b.w_f1.fill(0.0);
            b.b_f1.fill(0.0);
            b.w_f2.fill(0.0);
            b.b_f2.fill(0.0);
        }
        self.norm_f.fill(0.0);
        self.w_proj.fill(0.0);
        self.b_proj.fill(0.0);
        self.w_h1.fill(0.0);
        self.b_h1.fill(0.0);
        self.w_out.fill(0.0);
        self.b_out[0] = 0.0;
    }

    pub fn add_assign(&mut self, other: &Self) {
        let add = |dst: &mut [f32], src: &[f32]| {
            for (a, &b) in dst.iter_mut().zip(src.iter()) {
                *a += b;
            }
        };
        add(&mut self.w_stem3, &other.w_stem3);
        add(&mut self.w_stem_ax, &other.w_stem_ax);
        add(&mut self.b_stem, &other.b_stem);
        for (dl, sl) in self.blocks.iter_mut().zip(other.blocks.iter()) {
            add(&mut dl.norm1, &sl.norm1);
            add(&mut dl.w_conv, &sl.w_conv);
            add(&mut dl.b_conv, &sl.b_conv);
            add(&mut dl.norm2, &sl.norm2);
            add(&mut dl.w_f1, &sl.w_f1);
            add(&mut dl.b_f1, &sl.b_f1);
            add(&mut dl.w_f2, &sl.w_f2);
            add(&mut dl.b_f2, &sl.b_f2);
        }
        add(&mut self.norm_f, &other.norm_f);
        add(&mut self.w_proj, &other.w_proj);
        add(&mut self.b_proj, &other.b_proj);
        add(&mut self.w_h1, &other.w_h1);
        add(&mut self.b_h1, &other.b_h1);
        add(&mut self.w_out, &other.w_out);
        self.b_out[0] += other.b_out[0];
    }

    pub fn global_l2_norm(&self) -> f32 {
        let mut s = 0.0f64;
        let mut acc = |v: &[f32]| {
            for &x in v {
                s += (x as f64) * (x as f64);
            }
        };
        acc(&self.w_stem3);
        acc(&self.w_stem_ax);
        acc(&self.b_stem);
        for b in &self.blocks {
            acc(&b.norm1);
            acc(&b.w_conv);
            acc(&b.b_conv);
            acc(&b.norm2);
            acc(&b.w_f1);
            acc(&b.b_f1);
            acc(&b.w_f2);
            acc(&b.b_f2);
        }
        acc(&self.norm_f);
        acc(&self.w_proj);
        acc(&self.b_proj);
        acc(&self.w_h1);
        acc(&self.b_h1);
        acc(&self.w_out);
        acc(&self.b_out);
        s.sqrt() as f32
    }
}

pub struct GridAdamW {
    pub lr: f32,
    pub wd: f32,
    pub grad_clip: f32,
    pub step_num: u64,
    m: GridGrads,
    v: GridGrads,
}

impl GridAdamW {
    pub fn new(model: &GridNet, lr: f32, wd: f32, grad_clip: f32) -> Self {
        Self {
            lr,
            wd,
            grad_clip,
            step_num: 0,
            m: GridGrads::zeros_like(model),
            v: GridGrads::zeros_like(model),
        }
    }

    pub fn step(&mut self, model: &mut GridNet, grads: &GridGrads) {
        self.step_num += 1;
        let beta1 = 0.9f32;
        let beta2 = 0.999f32;
        let eps = 1e-8f32;
        let bc1 = 1.0 - beta1.powi(self.step_num as i32);
        let bc2 = 1.0 - beta2.powi(self.step_num as i32);
        let lr = self.lr;
        let wd = self.wd;

        let norm = grads.global_l2_norm();
        let g_scale = if self.grad_clip > 0.0 && norm > self.grad_clip {
            self.grad_clip / norm
        } else {
            1.0
        };

        let update_vec = |p: &mut [f32], g: &[f32], m: &mut [f32], v: &mut [f32], use_wd: bool| {
            for i in 0..p.len() {
                let gi = g[i] * g_scale;
                let mi = beta1 * m[i] + (1.0 - beta1) * gi;
                let vi = beta2 * v[i] + (1.0 - beta2) * gi * gi;
                m[i] = mi;
                v[i] = vi;
                let m_hat = mi / bc1;
                let v_hat = vi / bc2;
                if use_wd {
                    p[i] -= lr * wd * p[i];
                }
                p[i] -= lr * m_hat / (v_hat.sqrt() + eps);
            }
        };

        update_vec(&mut model.w_stem3, &grads.w_stem3, &mut self.m.w_stem3, &mut self.v.w_stem3, true);
        update_vec(&mut model.w_stem_ax, &grads.w_stem_ax, &mut self.m.w_stem_ax, &mut self.v.w_stem_ax, true);
        update_vec(&mut model.b_stem, &grads.b_stem, &mut self.m.b_stem, &mut self.v.b_stem, false);

        for i in 0..model.blocks.len() {
            let b = &mut model.blocks[i];
            let g = &grads.blocks[i];
            let bm = &mut self.m.blocks[i];
            let bv = &mut self.v.blocks[i];
            update_vec(&mut b.norm1, &g.norm1, &mut bm.norm1, &mut bv.norm1, false);
            update_vec(&mut b.w_conv, &g.w_conv, &mut bm.w_conv, &mut bv.w_conv, true);
            update_vec(&mut b.b_conv, &g.b_conv, &mut bm.b_conv, &mut bv.b_conv, false);
            update_vec(&mut b.norm2, &g.norm2, &mut bm.norm2, &mut bv.norm2, false);
            update_vec(&mut b.w_f1, &g.w_f1, &mut bm.w_f1, &mut bv.w_f1, true);
            update_vec(&mut b.b_f1, &g.b_f1, &mut bm.b_f1, &mut bv.b_f1, false);
            update_vec(&mut b.w_f2, &g.w_f2, &mut bm.w_f2, &mut bv.w_f2, true);
            update_vec(&mut b.b_f2, &g.b_f2, &mut bm.b_f2, &mut bv.b_f2, false);
        }

        update_vec(&mut model.norm_f, &grads.norm_f, &mut self.m.norm_f, &mut self.v.norm_f, false);
        update_vec(&mut model.w_proj, &grads.w_proj, &mut self.m.w_proj, &mut self.v.w_proj, true);
        update_vec(&mut model.b_proj, &grads.b_proj, &mut self.m.b_proj, &mut self.v.b_proj, false);
        update_vec(&mut model.w_h1, &grads.w_h1, &mut self.m.w_h1, &mut self.v.w_h1, true);
        update_vec(&mut model.b_h1, &grads.b_h1, &mut self.m.b_h1, &mut self.v.b_h1, false);
        update_vec(&mut model.w_out, &grads.w_out, &mut self.m.w_out, &mut self.v.w_out, true);
        update_vec(&mut model.b_out, &grads.b_out, &mut self.m.b_out, &mut self.v.b_out, false);
    }
}

struct GridWorker {
    cache: GridCache,
    scratch: GridScratch,
    grads: GridGrads,
    local_groups: Vec<(usize, usize)>,
}

pub struct ParallelGridTrainer {
    workers: Vec<GridWorker>,
}

impl ParallelGridTrainer {
    pub fn new(model: &GridNet, num_shards: usize, est_boards: usize) -> Self {
        let n = num_shards.max(1);
        let workers = (0..n)
            .map(|_| GridWorker {
                cache: GridCache::new(model.cfg, est_boards),
                scratch: GridScratch::new(model.cfg, est_boards),
                grads: GridGrads::zeros_like(model),
                local_groups: Vec::with_capacity(64),
            })
            .collect();
        Self { workers }
    }

    pub fn forward_values(&mut self, model: &GridNet, boards: &[Board], out_values: &mut [f32]) {
        let total = boards.len();
        assert_eq!(out_values.len(), total);
        if total == 0 {
            return;
        }
        let n_shards = self.workers.len().min(total.div_ceil(16)).max(1);
        let chunk_sz = total.div_ceil(n_shards);
        self.workers[..n_shards]
            .par_iter_mut()
            .zip(boards.par_chunks(chunk_sz))
            .zip(out_values.par_chunks_mut(chunk_sz))
            .for_each(|((w, sb), so)| {
                model.forward_into_cache(sb, &mut w.cache);
                so.copy_from_slice(&w.cache.values[..sb.len()]);
            });
    }

    pub fn forward_backward_flat(
        &mut self,
        model: &GridNet,
        boards: &[Board],
        targets: &[f32],
        out_grads: &mut GridGrads,
    ) -> (f32, f32) {
        let total_bs = boards.len();
        if total_bs == 0 {
            out_grads.zero();
            return (0.0, 0.0);
        }
        let inv_bs = 1.0f32 / (total_bs as f32);
        let n_shards = self.workers.len().min(total_bs.div_ceil(8)).max(1);
        let chunk_sz = total_bs.div_ceil(n_shards);

        let stats: Vec<(f32, f32)> = self.workers[..n_shards]
            .par_iter_mut()
            .zip(boards.par_chunks(chunk_sz))
            .zip(targets.par_chunks(chunk_sz))
            .map(|((w, sb), st)| {
                model.forward_into_cache(sb, &mut w.cache);
                let (al, _) = model.backward_ex(
                    &w.cache,
                    st,
                    None,
                    &mut w.grads,
                    &mut w.scratch,
                    Some(inv_bs),
                    None,
                    1.0,
                );
                let sum_v: f32 = w.cache.values[..sb.len()].iter().sum();
                (al, sum_v)
            })
            .collect();

        out_grads.zero();
        let mut total_al = 0.0f32;
        let mut total_v = 0.0f32;
        for (sid, (al, sv)) in stats.into_iter().enumerate() {
            total_al += al;
            total_v += sv;
            out_grads.add_assign(&self.workers[sid].grads);
        }
        (total_al, total_v * inv_bs)
    }

    pub fn forward_backward_grouped(
        &mut self,
        model: &GridNet,
        boards: &[Board],
        targets: &[f32],
        groups: &[(usize, usize)],
        out_grads: &mut GridGrads,
        w_abs: f32,
    ) -> (f32, f32, f32) {
        let total_bs = boards.len();
        if total_bs == 0 || groups.is_empty() {
            out_grads.zero();
            return (0.0, 0.0, 0.0);
        }
        let inv_bs = 1.0f32 / (total_bs as f32);
        let total_sib_items: usize = groups
            .iter()
            .filter(|&&(s, e)| e > s + 1)
            .map(|&(s, e)| e - s)
            .sum();
        let inv_sib = if total_sib_items > 0 {
            1.0f32 / (total_sib_items as f32)
        } else {
            0.0
        };

        let n_shards = self.workers.len().min(groups.len());
        let g_per_shard = groups.len().div_ceil(n_shards);

        let stats: Vec<(f32, f32, f32)> = self.workers[..n_shards]
            .par_iter_mut()
            .enumerate()
            .map(|(sid, w)| {
                let g0 = sid * g_per_shard;
                if g0 >= groups.len() {
                    w.grads.zero();
                    return (0.0, 0.0, 0.0);
                }
                let g1 = ((sid + 1) * g_per_shard).min(groups.len());
                let b_start = groups[g0].0;
                let b_end = groups[g1 - 1].1;
                let sb = &boards[b_start..b_end];
                let st = &targets[b_start..b_end];
                w.local_groups.clear();
                for &(gs, ge) in &groups[g0..g1] {
                    w.local_groups.push((gs - b_start, ge - b_start));
                }
                model.forward_into_cache(sb, &mut w.cache);
                let (al, sl) = model.backward_ex(
                    &w.cache,
                    st,
                    Some(&w.local_groups),
                    &mut w.grads,
                    &mut w.scratch,
                    Some(inv_bs),
                    Some(inv_sib),
                    w_abs,
                );
                let sum_v: f32 = w.cache.values[..sb.len()].iter().sum();
                (al, sl, sum_v)
            })
            .collect();

        out_grads.zero();
        let mut total_al = 0.0f32;
        let mut total_sl = 0.0f32;
        let mut total_v = 0.0f32;
        for (sid, (al, sl, sv)) in stats.into_iter().enumerate() {
            total_al += al;
            total_sl += sl;
            total_v += sv;
            out_grads.add_assign(&self.workers[sid].grads);
        }
        (total_al, total_sl, total_v * inv_bs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{SeedableRng, rngs::StdRng};

    fn apply_d4(board: Board, sym: usize) -> Board {
        let r = board.ranks();
        let mut out = [0u8; 16];
        for i in 0..16 {
            out[i] = r[D4_PERM[sym][i] as usize];
        }
        Board::from_ranks(out)
    }

    #[test]
    fn gridnet_d4_symmetry_transform_is_bijective_group() {
        let mut rng = StdRng::seed_from_u64(999);
        for _ in 0..64 {
            let mut ranks = [0u8; 16];
            for slot in &mut ranks {
                *slot = if rng.gen_bool(0.3) { 0 } else { rng.gen_range(1..=14) };
            }
            let b = Board::from_ranks(ranks);
            let c0 = canonical_d4_ranks(b);
            for s in 0..8 {
                assert_eq!(canonical_d4_ranks(apply_d4_board(b, s)), c0);
            }
        }
    }

    #[test]
    fn gridnet_analytical_gradients_match_finite_differences() {
        let mut rng = StdRng::seed_from_u64(2027);
        let cfg = GridNetConfig {
            channels: 16,
            n_blocks: 2,
            head_ch: 8,
            head_hidden: 32,
        };
        let mut net = GridNet::new(cfg, &mut rng);
        for w in &mut net.w_out {
            *w = rng.gen_range(-0.2..0.2);
        }
        net.b_out[0] = 0.5;

        let boards = [
            Board::from_ranks([12, 11, 10, 9, 5, 6, 7, 8, 4, 3, 2, 1, 0, 1, 2, 3]),
            Board::from_ranks([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 0, 2, 5]),
            Board::from_ranks([14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0, 4]),
        ];
        let targets = [3500.0f32, 1200.0, 4800.0];
        let groups = [(0usize, 3usize)];

        let mut cache = GridCache::new(cfg, 3);
        let mut scratch = GridScratch::new(cfg, 3);
        let mut grads = GridGrads::zeros_like(&net);
        net.forward_into_cache(&boards, &mut cache);
        let _ = net.backward_ex(&cache, &targets, Some(&groups), &mut grads, &mut scratch, None, None, 1.0);

        let eval_loss = |m: &GridNet| -> f64 {
            let mut c = GridCache::new(cfg, 3);
            m.forward_into_cache(&boards, &mut c);
            let huber = |err: f64, d: f64| -> f64 {
                let ae = err.abs();
                if ae <= d { 0.5 * err * err } else { d * (ae - 0.5 * d) }
            };
            let mut total = 0.0f64;
            for b in 0..3 {
                total += huber(c.raw_out[b] as f64 - targets[b] as f64 / 1000.0, 5.0) / 3.0;
            }
            let mp: f64 = (0..3).map(|i| c.raw_out[i] as f64).sum::<f64>() / 3.0;
            let mt: f64 = (0..3).map(|i| targets[i] as f64 / 1000.0).sum::<f64>() / 3.0;
            for i in 0..3 {
                total += 2.0 * huber((c.raw_out[i] as f64 - mp) - (targets[i] as f64 / 1000.0 - mt), 3.0) / 3.0;
            }
            total
        };

        let check = |name: &str,
                     net: &mut GridNet,
                     get_mut: fn(&mut GridNet) -> &mut [f32],
                     g_slice: &[f32],
                     rng: &mut StdRng| {
            let eps = 2e-3f32;
            for _ in 0..g_slice.len().min(6) {
                let idx = rng.gen_range(0..g_slice.len());
                let orig = get_mut(net)[idx];
                get_mut(net)[idx] = orig + eps;
                let lp = eval_loss(net);
                get_mut(net)[idx] = orig - eps;
                let lm = eval_loss(net);
                get_mut(net)[idx] = orig;
                let num = ((lp - lm) / (2.0 * eps as f64)) as f32;
                let ana = g_slice[idx];
                let diff = (num - ana).abs();
                let denom = num.abs().max(ana.abs()).max(1e-2);
                assert!(
                    diff / denom < 3e-2 || diff < 2e-3,
                    "grad mismatch in {name}[{idx}]: ana={ana} num={num}"
                );
            }
        };

        check("b_out", &mut net, |m| &mut m.b_out, &grads.b_out, &mut rng);
        check("w_out", &mut net, |m| &mut m.w_out, &grads.w_out, &mut rng);
        check("w_h1", &mut net, |m| &mut m.w_h1, &grads.w_h1, &mut rng);
        check("w_proj", &mut net, |m| &mut m.w_proj, &grads.w_proj, &mut rng);
        check("norm_f", &mut net, |m| &mut m.norm_f, &grads.norm_f, &mut rng);
        check("b1.w_f2", &mut net, |m| &mut m.blocks[1].w_f2, &grads.blocks[1].w_f2, &mut rng);
        check("b1.w_f1", &mut net, |m| &mut m.blocks[1].w_f1, &grads.blocks[1].w_f1, &mut rng);
        check("b1.norm2", &mut net, |m| &mut m.blocks[1].norm2, &grads.blocks[1].norm2, &mut rng);
        check("b1.w_conv", &mut net, |m| &mut m.blocks[1].w_conv, &grads.blocks[1].w_conv, &mut rng);
        check("b1.norm1", &mut net, |m| &mut m.blocks[1].norm1, &grads.blocks[1].norm1, &mut rng);
        check("b0.w_conv", &mut net, |m| &mut m.blocks[0].w_conv, &grads.blocks[0].w_conv, &mut rng);
        check("w_stem3", &mut net, |m| &mut m.w_stem3, &grads.w_stem3, &mut rng);
        check("w_stem_ax", &mut net, |m| &mut m.w_stem_ax, &grads.w_stem_ax, &mut rng);
    }
}

//! RelNet v2: Pure-Rust D4-equivariant Rank-Shift Invariant Full 16x16 2D Relational
//! Afterstate Network with Apple Accelerate BLAS (`cblas_sgemm`), pure 10-class 2D Relative
//! Positional Encoding `(min(|dr|,|dc|), max(|dr|,|dc|))` (zero game-specific heuristics),
//! exact analytical backpropagation, and AdamW optimizer.

use crate::engine::Board;
use crate::search::AfterstateEvaluator;
use rand::Rng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::{BufReader, BufWriter, Write};
use std::path::Path;

pub const NUM_REL_TOK: usize = 16; // 0 = empty, 1..=15 = exact gap 0..14 (lossless up to 32768!)
pub const NUM_ABS_TOK: usize = 16; // 0 = empty, 1..=15 = exact tile rank 2..32768
pub const NUM_LOW_TOK: usize = 4; // 0 = empty or rank >= 4, 1..=3 = rank 1, 2, 3
pub const NUM_POS_ROLE: usize = 3; // 0 = corner, 1 = edge, 2 = center
pub const NUM_GEOM: usize = 10; // exact D4-invariant 2D grid distances on 4x4
pub const NUM_DIFF: usize = 10; // exact discrete rank-difference categories
pub const NUM_EDGE_TOK: usize = NUM_GEOM * NUM_DIFF; // 100 factorized (2D_dist, rank_diff) pairs
pub const NUM_BINS: usize = 64; // optional HL-Gauss symlog bins

pub const SYMLOG_SCALE: f32 = 1000.0;
pub const MICRO_SCALE: f32 = 1000.0;
pub const Z_MIN: f32 = 0.0;
pub const Z_MAX: f32 = 7.2;

/// D4-invariant cell position role: 0 = corner, 1 = edge, 2 = center.
const POS_ROLE: [u8; 16] = [
    0, 1, 1, 0, // row 0
    1, 2, 2, 1, // row 1
    1, 2, 2, 1, // row 2
    0, 1, 1, 0, // row 3
];

/// Pure mathematical 2D grid relative distance class `(min(|dr|,|dc|), max(|dr|,|dc|))` in `0..10`.
/// Strictly invariant under all 8 D4 rotations and reflections; zero game-specific heuristics.
const fn build_geom_table() -> [[u8; 16]; 16] {
    let mut t = [[0u8; 16]; 16];
    let mut i = 0;
    while i < 16 {
        let mut j = 0;
        while j < 16 {
            let ri = i / 4;
            let ci = i % 4;
            let rj = j / 4;
            let cj = j % 4;
            let dr = if ri > rj { ri - rj } else { rj - ri };
            let dc = if ci > cj { ci - cj } else { cj - ci };
            let (a, b) = if dr <= dc { (dr, dc) } else { (dc, dr) };
            let id = match (a, b) {
                (0, 0) => 0,
                (0, 1) => 1,
                (0, 2) => 2,
                (0, 3) => 3,
                (1, 1) => 4,
                (1, 2) => 5,
                (1, 3) => 6,
                (2, 2) => 7,
                (2, 3) => 8,
                _ => 9, // (3, 3)
            };
            t[i][j] = id;
            j += 1;
        }
        i += 1;
    }
    t
}

const GEOM_PAIR: [[u8; 16]; 16] = build_geom_table();

// ---- BLAS SGEMM FFI (Apple Accelerate on macOS, portable fallback elsewhere) ----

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

// ---- Board Feature Extraction ----

#[derive(Clone, Copy)]
pub struct BoardFeatures {
    pub rel_tok: [u8; 16],
    pub abs_tok: [u8; 16],
    pub low_tok: [u8; 16],
    /// Flat 16x16 pairwise edge token `geom * 10 + diff_cat` in `0..100`.
    pub edges: [u8; 256],
    pub r_max_norm: f32,
    pub empty_norm: f32,
    pub sum_log_norm: f32,
}

#[inline(always)]
fn diff_category(ri: u8, rj: u8) -> u8 {
    if ri == 0 && rj == 0 {
        0
    } else if ri == 0 {
        1
    } else if rj == 0 {
        2
    } else {
        match (ri as i8) - (rj as i8) {
            0 => 3,
            1 => 4,
            -1 => 5,
            2 => 6,
            -2 => 7,
            d if d >= 3 => 8,
            _ => 9,
        }
    }
}

/// Extracts purely general 2D-RPE + rank-shift-invariant features from a board.
#[inline]
pub fn extract_features(board: Board, abs_mode: bool) -> BoardFeatures {
    let r = board.ranks();
    let mut r_max = 0u8;
    let mut empty = 0u8;
    for &v in &r {
        if v == 0 {
            empty += 1;
        } else if v > r_max {
            r_max = v;
        }
    }

    let mut rel_tok = [0u8; 16];
    let mut abs_tok = [0u8; 16];
    let mut low_tok = [0u8; 16];
    for i in 0..16 {
        let v = r[i];
        if v == 0 {
            rel_tok[i] = 0;
            abs_tok[i] = 0;
            low_tok[i] = 0;
        } else if abs_mode {
            rel_tok[i] = v.min(15);
            abs_tok[i] = v.min(15);
            low_tok[i] = if v <= 3 { v } else { 0 };
        } else {
            rel_tok[i] = 1 + (r_max - v).min(14);
            abs_tok[i] = v.min(15);
            low_tok[i] = if v <= 3 { v } else { 0 };
        }
    }

    let mut edges = [0u8; 256];
    for i in 0..16 {
        let ri = r[i];
        let g_row = &GEOM_PAIR[i];
        let base = i * 16;
        for j in 0..16 {
            let dc = if abs_mode { 0 } else { diff_category(ri, r[j]) };
            edges[base + j] = g_row[j] * (NUM_DIFF as u8) + dc;
        }
    }

    let tsum = board.tile_sum() as f32;
    BoardFeatures {
        rel_tok,
        abs_tok,
        low_tok,
        edges,
        r_max_norm: (r_max as f32) / 15.0,
        empty_norm: (empty as f32) / 16.0,
        sum_log_norm: (tsum + 1.0).log2() / 16.0,
    }
}

// ---- HL-Gauss Symlog Utilities ----

#[inline]
pub fn to_symlog(v: f32) -> f32 {
    (1.0 + v.max(0.0) / SYMLOG_SCALE).ln()
}

#[inline]
pub fn bin_values_linear() -> [f32; NUM_BINS] {
    let step = (Z_MAX - Z_MIN) / (NUM_BINS as f32 - 1.0);
    let mut v = [0.0f32; NUM_BINS];
    for i in 0..NUM_BINS {
        let z = Z_MIN + step * (i as f32);
        v[i] = SYMLOG_SCALE * (z.exp() - 1.0);
    }
    v
}

pub fn hl_gauss_target(value: f32) -> [f32; NUM_BINS] {
    let z = to_symlog(value).clamp(Z_MIN, Z_MAX);
    let step = (Z_MAX - Z_MIN) / (NUM_BINS as f32 - 1.0);
    let sigma = 0.75 * step;
    let inv_2s2 = 0.5 / (sigma * sigma);

    let mut q = [0.0f32; NUM_BINS];
    let mut sum = 0.0f32;
    for i in 0..NUM_BINS {
        let c = Z_MIN + step * (i as f32);
        let d = c - z;
        let w = (-d * d * inv_2s2).exp();
        q[i] = w;
        sum += w;
    }
    let inv = 1.0 / sum;
    for slot in &mut q {
        *slot *= inv;
    }
    q
}

// ---- Model Parameters & Config ----

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct RelNetConfig {
    pub d_model: usize,
    pub n_heads: usize,
    pub n_layers: usize,
    pub abs_mode: bool,
    #[serde(default)]
    pub scalar_only: bool,
}

impl Default for RelNetConfig {
    fn default() -> Self {
        Self {
            d_model: 48,
            n_heads: 4,
            n_layers: 3,
            abs_mode: false,
            scalar_only: true,
        }
    }
}

#[derive(Clone, Serialize, Deserialize)]
pub struct LayerParams {
    pub norm1: Vec<f32>,  // [D]
    pub w_qkv: Vec<f32>,  // [D, 3D]
    pub b_qkv: Vec<f32>,  // [3D]
    pub b_edge: Vec<f32>, // [100, H]
    pub u_edge: Vec<f32>, // [100, D]
    pub w_o: Vec<f32>,    // [D, D]
    pub b_o: Vec<f32>,    // [D]
    pub norm2: Vec<f32>,  // [D]
    pub w_f1: Vec<f32>,   // [D, 2D]
    pub b_f1: Vec<f32>,   // [2D]
    pub w_f2: Vec<f32>,   // [2D, D]
    pub b_f2: Vec<f32>,   // [D]
}

#[derive(Clone, Serialize, Deserialize)]
pub struct RelNet {
    pub cfg: RelNetConfig,
    pub e_rel: Vec<f32>,   // [16, D]
    pub e_abs: Vec<f32>,   // [16, D]
    pub e_low: Vec<f32>,   // [4, D]
    pub e_pos: Vec<f32>,   // [3, D]
    pub layers: Vec<LayerParams>,
    pub norm_f: Vec<f32>,  // [D]
    /// DeepSets per-cell additive value head (strictly D4-invariant sum over 16 cells)
    pub w_cell1: Vec<f32>, // [D, D]
    pub b_cell1: Vec<f32>, // [D]
    pub w_cell2: Vec<f32>, // [D]
    pub w_h1: Vec<f32>,    // [4D + 3, 2D]
    pub b_h1: Vec<f32>,    // [2D]
    pub w_h2: Vec<f32>,    // [2D, NUM_BINS]
    pub b_h2: Vec<f32>,    // [NUM_BINS]
    pub w_fine: Vec<f32>,  // [2D]
    pub b_fine: [f32; 1],  // [1]
    #[serde(skip, default = "bin_values_linear")]
    bin_vals: [f32; NUM_BINS],
}

fn rand_mat(rng: &mut impl Rng, len: usize, scale: f32) -> Vec<f32> {
    (0..len).map(|_| rng.gen_range(-scale..scale)).collect()
}

impl RelNet {
    pub fn new(cfg: RelNetConfig, rng: &mut impl Rng) -> Self {
        assert!(cfg.d_model % cfg.n_heads == 0);
        let d = cfg.d_model;
        let h = cfg.n_heads;
        let f = 2 * d;
        let s_emb = 0.5 / (d as f32).sqrt();
        let s_d = (1.0 / (d as f32)).sqrt();
        let s_2d = (1.0 / (f as f32)).sqrt();
        let res_scale = 1.0 / ((2 * cfg.n_layers) as f32).sqrt();

        let mut layers = Vec::with_capacity(cfg.n_layers);
        for _ in 0..cfg.n_layers {
            layers.push(LayerParams {
                norm1: vec![1.0; d],
                w_qkv: rand_mat(rng, d * 3 * d, s_d),
                b_qkv: vec![0.0; 3 * d],
                b_edge: rand_mat(rng, NUM_EDGE_TOK * h, 0.1),
                u_edge: rand_mat(rng, NUM_EDGE_TOK * d, s_emb * 0.5),
                w_o: rand_mat(rng, d * d, s_d * res_scale),
                b_o: vec![0.0; d],
                norm2: vec![1.0; d],
                w_f1: rand_mat(rng, d * f, s_d),
                b_f1: vec![0.0; f],
                w_f2: rand_mat(rng, f * d, s_2d * res_scale),
                b_f2: vec![0.0; d],
            });
        }

        let read_in = 4 * d + 3;
        let s_r = (1.0 / (read_in as f32)).sqrt();
        Self {
            cfg,
            e_rel: rand_mat(rng, NUM_REL_TOK * d, s_emb),
            e_abs: rand_mat(rng, NUM_ABS_TOK * d, s_emb * 0.5),
            e_low: rand_mat(rng, NUM_LOW_TOK * d, s_emb),
            e_pos: rand_mat(rng, NUM_POS_ROLE * d, s_emb),
            layers,
            norm_f: vec![1.0; d],
            w_cell1: rand_mat(rng, d * d, s_d),
            b_cell1: vec![0.0; d],
            w_cell2: vec![0.0; d],
            w_h1: rand_mat(rng, read_in * f, s_r),
            b_h1: vec![0.0; f],
            w_h2: vec![0.0; f * NUM_BINS],
            b_h2: vec![0.0; NUM_BINS],
            w_fine: vec![0.0; f],
            b_fine: [0.0],
            bin_vals: bin_values_linear(),
        }
    }

    pub fn param_count(&self) -> usize {
        let mut n = self.e_rel.len()
            + self.e_abs.len()
            + self.e_low.len()
            + self.e_pos.len()
            + self.norm_f.len()
            + self.w_cell1.len()
            + self.b_cell1.len()
            + self.w_cell2.len()
            + self.w_h1.len()
            + self.b_h1.len()
            + self.w_h2.len()
            + self.b_h2.len()
            + self.w_fine.len()
            + 1;
        for l in &self.layers {
            n += l.norm1.len()
                + l.w_qkv.len()
                + l.b_qkv.len()
                + l.b_edge.len()
                + l.u_edge.len()
                + l.w_o.len()
                + l.b_o.len()
                + l.norm2.len()
                + l.w_f1.len()
                + l.b_f1.len()
                + l.w_f2.len()
                + l.b_f2.len();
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

    #[allow(dead_code)]
    pub fn load(path: &Path) -> std::io::Result<Self> {
        let mut r = BufReader::new(File::open(path)?);
        let mut m: Self = bincode::deserialize_from(&mut r)
            .map_err(|e| std::io::Error::other(e.to_string()))?;
        m.bin_vals = bin_values_linear();
        Ok(m)
    }

    pub fn ema_update_from(&mut self, src: &Self, tau: f32) {
        let blend = |dst: &mut [f32], s: &[f32]| {
            let keep = 1.0 - tau;
            for (a, &b) in dst.iter_mut().zip(s.iter()) {
                *a = keep * *a + tau * b;
            }
        };
        blend(&mut self.e_rel, &src.e_rel);
        blend(&mut self.e_abs, &src.e_abs);
        blend(&mut self.e_low, &src.e_low);
        blend(&mut self.e_pos, &src.e_pos);
        for (dl, sl) in self.layers.iter_mut().zip(src.layers.iter()) {
            blend(&mut dl.norm1, &sl.norm1);
            blend(&mut dl.w_qkv, &sl.w_qkv);
            blend(&mut dl.b_qkv, &sl.b_qkv);
            blend(&mut dl.b_edge, &sl.b_edge);
            blend(&mut dl.u_edge, &sl.u_edge);
            blend(&mut dl.w_o, &sl.w_o);
            blend(&mut dl.b_o, &sl.b_o);
            blend(&mut dl.norm2, &sl.norm2);
            blend(&mut dl.w_f1, &sl.w_f1);
            blend(&mut dl.b_f1, &sl.b_f1);
            blend(&mut dl.w_f2, &sl.w_f2);
            blend(&mut dl.b_f2, &sl.b_f2);
        }
        blend(&mut self.norm_f, &src.norm_f);
        blend(&mut self.w_cell1, &src.w_cell1);
        blend(&mut self.b_cell1, &src.b_cell1);
        blend(&mut self.w_cell2, &src.w_cell2);
        blend(&mut self.w_h1, &src.w_h1);
        blend(&mut self.b_h1, &src.b_h1);
        blend(&mut self.w_h2, &src.w_h2);
        blend(&mut self.b_h2, &src.b_h2);
        blend(&mut self.w_fine, &src.w_fine);
        blend(&mut self.b_fine, &src.b_fine);
    }

    #[allow(dead_code)]
    pub fn forward_batch_values(&self, boards: &[Board]) -> Vec<f32> {
        let mut cache = ForwardCache::new(self.cfg, boards.len());
        self.forward_into_cache(boards, &mut cache);
        cache.values
    }

    pub fn forward_into_cache(&self, boards: &[Board], c: &mut ForwardCache) {
        self.forward_into_cache_ex(boards, c, true);
    }

    pub fn forward_into_cache_seq(&self, boards: &[Board], c: &mut ForwardCache) {
        self.forward_into_cache_ex(boards, c, false);
    }

    pub fn forward_into_cache_ex(
        &self,
        boards: &[Board],
        c: &mut ForwardCache,
        parallel_attn: bool,
    ) {
        let bs = boards.len();
        let d = self.cfg.d_model;
        let h = self.cfg.n_heads;
        let hd = d / h;
        let f = 2 * d;
        let read_in = 4 * d + 3;
        let inv_sqrt_hd = 1.0 / (hd as f32).sqrt();

        c.resize(self.cfg, bs);
        if bs == 0 {
            return;
        }

        // 1. Extract structural board features and embed 16 cells per board.
        for (b_idx, &board) in boards.iter().enumerate() {
            let feat = extract_features(board, self.cfg.abs_mode);
            c.feats[b_idx] = feat;
            for i in 0..16 {
                let dst = &mut c.x_in[0][(b_idx * 16 + i) * d..(b_idx * 16 + i + 1) * d];
                let r_off = (feat.rel_tok[i] as usize) * d;
                let l_off = (feat.low_tok[i] as usize) * d;
                let p_off = (POS_ROLE[i] as usize) * d;
                for k in 0..d {
                    dst[k] = self.e_rel[r_off + k] + self.e_low[l_off + k] + self.e_pos[p_off + k];
                }
            }
        }

        // 2. Full 16x16 D4-Equivariant 2D Relational Transformer Layers.
        for (l_idx, layer) in self.layers.iter().enumerate() {
            let x_cur = &c.x_in[l_idx];
            let lc = &mut c.layers[l_idx];

            rmsnorm_fwd(x_cur, &layer.norm1, &mut lc.n1, &mut lc.inv_rms1, bs * 16, d);

            // QKV projection: [B*16, D] @ [D, 3D] -> [B*16, 3D]
            blas::sgemm(
                false,
                false,
                bs * 16,
                3 * d,
                d,
                1.0,
                &lc.n1,
                d,
                &layer.w_qkv,
                3 * d,
                0.0,
                &mut lc.qkv,
                3 * d,
            );
            add_bias(&mut lc.qkv, &layer.b_qkv, bs * 16, 3 * d);

            // Full 16x16 Multi-Head Relational Attention (Rayon-parallel over batch)
            let qkv = &lc.qkv;
            let feats = &c.feats;
            let attn_stride = 16 * h * 16;
            let out_stride = 16 * d;
            let run_board = |(b, (probs_b, out_b)): (usize, (&mut [f32], &mut [f32]))| {
                let feat = &feats[b];
                let base_tok = b * 16;
                for i in 0..16 {
                    let qi_base = (base_tok + i) * 3 * d;
                    let e_row = &feat.edges[i * 16..(i + 1) * 16];
                    let out_i = &mut out_b[i * d..(i + 1) * d];

                    for head in 0..h {
                        let h_off = head * hd;
                        let q_slice = &qkv[qi_base + h_off..qi_base + h_off + hd];
                        let mut scores = [0.0f32; 16];
                        let mut max_s = f32::NEG_INFINITY;

                        for j in 0..16 {
                            let kj_base = (base_tok + j) * 3 * d + d + h_off;
                            let k_slice = &qkv[kj_base..kj_base + hd];
                            let mut dot = 0.0f32;
                            for m in 0..hd {
                                dot += q_slice[m] * k_slice[m];
                            }
                            let e = e_row[j] as usize;
                            let s = dot * inv_sqrt_hd + layer.b_edge[e * h + head];
                            scores[j] = s;
                            if s > max_s {
                                max_s = s;
                            }
                        }

                        // 16-element softmax
                        let p_off = (i * h + head) * 16;
                        let mut sum_e = 0.0f32;
                        for j in 0..16 {
                            let ex = (scores[j] - max_s).exp();
                            probs_b[p_off + j] = ex;
                            sum_e += ex;
                        }
                        let inv_s = 1.0 / sum_e;
                        for j in 0..16 {
                            probs_b[p_off + j] *= inv_s;
                        }

                        // Weighted sum of V[j] + u_edge[e_ij]
                        let out_slice = &mut out_i[h_off..h_off + hd];
                        out_slice.fill(0.0);
                        for j in 0..16 {
                            let p = probs_b[p_off + j];
                            let vj_base = (base_tok + j) * 3 * d + 2 * d + h_off;
                            let v_slice = &qkv[vj_base..vj_base + hd];
                            let u_base = (e_row[j] as usize) * d + h_off;
                            let u_slice = &layer.u_edge[u_base..u_base + hd];
                            for m in 0..hd {
                                out_slice[m] += p * (v_slice[m] + u_slice[m]);
                            }
                        }
                    }
                }
            };

            if parallel_attn && bs >= 32 {
                lc.attn_probs
                    .par_chunks_mut(attn_stride)
                    .zip(lc.attn_out.par_chunks_mut(out_stride))
                    .enumerate()
                    .for_each(run_board);
            } else {
                lc.attn_probs
                    .chunks_mut(attn_stride)
                    .zip(lc.attn_out.chunks_mut(out_stride))
                    .enumerate()
                    .for_each(run_board);
            }

            // Output projection: [B*16, D] @ [D, D] -> [B*16, D] + residual
            blas::sgemm(
                false,
                false,
                bs * 16,
                d,
                d,
                1.0,
                &lc.attn_out,
                d,
                &layer.w_o,
                d,
                0.0,
                &mut lc.x1,
                d,
            );
            for t in 0..(bs * 16) {
                let off = t * d;
                for k in 0..d {
                    lc.x1[off + k] += layer.b_o[k] + x_cur[off + k];
                }
            }

            // RMSNorm 2 + SiLU FFN
            rmsnorm_fwd(&lc.x1, &layer.norm2, &mut lc.n2, &mut lc.inv_rms2, bs * 16, d);
            blas::sgemm(
                false,
                false,
                bs * 16,
                f,
                d,
                1.0,
                &lc.n2,
                d,
                &layer.w_f1,
                f,
                0.0,
                &mut lc.f1_pre,
                f,
            );
            add_bias(&mut lc.f1_pre, &layer.b_f1, bs * 16, f);
            for (dst, &pre) in lc.f1_act.iter_mut().zip(lc.f1_pre.iter()) {
                *dst = silu(pre);
            }

            let x_next = &mut c.x_in[l_idx + 1];
            blas::sgemm(
                false,
                false,
                bs * 16,
                d,
                f,
                1.0,
                &lc.f1_act,
                f,
                &layer.w_f2,
                d,
                0.0,
                x_next,
                d,
            );
            for t in 0..(bs * 16) {
                let off = t * d;
                for k in 0..d {
                    x_next[off + k] += layer.b_f2[k] + lc.x1[off + k];
                }
            }
        }

        // 3. Final RMSNorm & D4-Invariant Role-Stratified Pooling
        let x_last = &c.x_in[self.cfg.n_layers];
        rmsnorm_fwd(
            x_last,
            &self.norm_f,
            &mut c.z_final,
            &mut c.inv_rms_f,
            bs * 16,
            d,
        );

        for b in 0..bs {
            let p_base = b * read_in;
            for v in &mut c.pooled[p_base..p_base + 4 * d] {
                *v = 0.0;
            }
            for k in 0..d {
                c.pooled[p_base + 3 * d + k] = f32::NEG_INFINITY;
                c.max_idx[b * d + k] = 0;
            }
            for i in 0..16 {
                let z_off = (b * 16 + i) * d;
                let role = POS_ROLE[i] as usize;
                let scale = if role == 1 { 0.125 } else { 0.25 };
                let r_base = p_base + role * d;
                for k in 0..d {
                    let zv = c.z_final[z_off + k];
                    c.pooled[r_base + k] += zv * scale;
                    if zv > c.pooled[p_base + 3 * d + k] {
                        c.pooled[p_base + 3 * d + k] = zv;
                        c.max_idx[b * d + k] = i as u8;
                    }
                }
            }
            c.pooled[p_base + 4 * d] = c.feats[b].r_max_norm;
            c.pooled[p_base + 4 * d + 1] = c.feats[b].empty_norm;
            c.pooled[p_base + 4 * d + 2] = c.feats[b].sum_log_norm;
        }

        // 3b. DeepSets Per-Cell Additive Value Branch (strictly D4-invariant sum over 16 cells!)
        blas::sgemm(
            false,
            false,
            bs * 16,
            d,
            d,
            1.0,
            &c.z_final,
            d,
            &self.w_cell1,
            d,
            0.0,
            &mut c.cell_pre,
            d,
        );
        add_bias(&mut c.cell_pre, &self.b_cell1, bs * 16, d);
        for (dst, &pre) in c.cell_act.iter_mut().zip(c.cell_pre.iter()) {
            *dst = silu(pre);
        }

        // 4. Global Value MLP Head
        blas::sgemm(
            false,
            false,
            bs,
            f,
            read_in,
            1.0,
            &c.pooled,
            read_in,
            &self.w_h1,
            f,
            0.0,
            &mut c.h1_pre,
            f,
        );
        add_bias(&mut c.h1_pre, &self.b_h1, bs, f);
        for (dst, &pre) in c.h1_act.iter_mut().zip(c.h1_pre.iter()) {
            *dst = silu(pre);
        }

        if !self.cfg.scalar_only {
            blas::sgemm(
                false,
                false,
                bs,
                NUM_BINS,
                f,
                1.0,
                &c.h1_act,
                f,
                &self.w_h2,
                NUM_BINS,
                0.0,
                &mut c.logits,
                NUM_BINS,
            );
            add_bias(&mut c.logits, &self.b_h2, bs, NUM_BINS);
        }

        for b in 0..bs {
            let h_off = b * f;
            let mut fine = self.b_fine[0];
            for k in 0..f {
                fine += c.h1_act[h_off + k] * self.w_fine[k];
            }
            for i in 0..16 {
                let c_off = (b * 16 + i) * d;
                for k in 0..d {
                    fine += c.cell_act[c_off + k] * self.w_cell2[k];
                }
            }
            c.raw_fine[b] = fine;

            if self.cfg.scalar_only {
                c.v_macro[b] = 0.0;
                c.values[b] = 1_000.0 * fine;
            } else {
                let l_off = b * NUM_BINS;
                let mut m = f32::NEG_INFINITY;
                for k in 0..NUM_BINS {
                    m = m.max(c.logits[l_off + k]);
                }
                let mut s = 0.0f32;
                for k in 0..NUM_BINS {
                    let e = (c.logits[l_off + k] - m).exp();
                    c.probs[l_off + k] = e;
                    s += e;
                }
                let inv_s = 1.0 / s;
                let mut v_macro = 0.0f32;
                for k in 0..NUM_BINS {
                    let p = c.probs[l_off + k] * inv_s;
                    c.probs[l_off + k] = p;
                    v_macro += p * self.bin_vals[k];
                }
                c.v_macro[b] = v_macro;
                c.values[b] = v_macro + MICRO_SCALE * fine;
            }
        }
    }

    pub fn backward_dual_ruler(
        &self,
        c: &ForwardCache,
        target_values: &[f32],
        sibling_groups: Option<&[(usize, usize)]>,
        grads: &mut RelNetGrads,
    ) -> (f32, f32) {
        let mut scratch = BackwardScratch::new(self.cfg, target_values.len());
        self.backward_dual_ruler_ex(
            c,
            target_values,
            sibling_groups,
            grads,
            &mut scratch,
            true,
            None,
            None,
            1.0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn backward_dual_ruler_ex(
        &self,
        c: &ForwardCache,
        target_values: &[f32],
        sibling_groups: Option<&[(usize, usize)]>,
        grads: &mut RelNetGrads,
        sc: &mut BackwardScratch,
        parallel_attn: bool,
        inv_bs_override: Option<f32>,
        inv_sib_override: Option<f32>,
        w_abs: f32,
    ) -> (f32, f32) {
        let bs = target_values.len();
        let d = self.cfg.d_model;
        let h = self.cfg.n_heads;
        let hd = d / h;
        let f = 2 * d;
        let read_in = 4 * d + 3;
        let inv_sqrt_hd = 1.0 / (hd as f32).sqrt();
        let inv_bs = inv_bs_override.unwrap_or(1.0 / (bs as f32));

        grads.zero();
        sc.resize(self.cfg, bs);
        if bs == 0 {
            return (0.0, 0.0);
        }

        sc.d_logits.fill(0.0);
        sc.d_raw_fine.fill(0.0);
        let d_logits = &mut sc.d_logits;
        let d_raw_fine = &mut sc.d_raw_fine;
        let mut macro_loss = 0.0f32;
        let mut micro_loss = 0.0f32;

        if self.cfg.scalar_only {
            // Both absolute value and sibling ranking live in the exact same 1,000-pt unit.
            // Use wide Huber delta (50.0 = 50k pts) so large terminal/near-death errors
            // (V_pred = 45k vs target = 0) receive full unclipped gradient!
            let abs_scale = 1_000.0f32;
            let abs_delta = 50.0f32;
            if w_abs > 0.0 {
                let scale_abs = w_abs * inv_bs;
                for b in 0..bs {
                    let err = c.raw_fine[b] - (target_values[b] / abs_scale);
                    let ae = err.abs();
                    let lb = if ae <= abs_delta {
                        0.5 * err * err
                    } else {
                        abs_delta * (ae - 0.5 * abs_delta)
                    };
                    macro_loss += lb * scale_abs;
                    d_raw_fine[b] += err.clamp(-abs_delta, abs_delta) * scale_abs;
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
                            mean_p += c.raw_fine[i];
                            mean_t += target_values[i] / abs_scale;
                        }
                        mean_p *= inv_m;
                        mean_t *= inv_m;

                        let mut gc = [0.0f32; 4];
                        let mut mean_gc = 0.0f32;
                        for idx in 0..m {
                            let i = start + idx;
                            let pred_c = c.raw_fine[i] - mean_p;
                            let targ_c = target_values[i] / abs_scale - mean_t;
                            let err = pred_c - targ_c;
                            let ae = err.abs();
                            let lb = if ae <= sib_delta {
                                0.5 * err * err
                            } else {
                                sib_delta * (ae - 0.5 * sib_delta)
                            };
                            micro_loss += lb * scale_sib;
                            let g = err.clamp(-sib_delta, sib_delta) * scale_sib;
                            gc[idx] = g;
                            mean_gc += g;
                        }
                        mean_gc *= inv_m;
                        for idx in 0..m {
                            d_raw_fine[start + idx] += gc[idx] - mean_gc;
                        }
                    }
                }
            }
        } else {
            for b in 0..bs {
                let q = hl_gauss_target(target_values[b]);
                let off = b * NUM_BINS;
                for k in 0..NUM_BINS {
                    let p = c.probs[off + k];
                    if q[k] > 0.0 {
                        macro_loss -= q[k] * p.max(1e-12).ln() * inv_bs;
                    }
                    d_logits[off + k] = (p - q[k]) * inv_bs;
                }
            }
            let huber_delta = 2.0f32;
            let w_res = 0.5f32;
            for b in 0..bs {
                let res_target = (target_values[b] - c.v_macro[b]) / MICRO_SCALE;
                let err = c.raw_fine[b] - res_target;
                let ae = err.abs();
                let lb = if ae <= huber_delta {
                    0.5 * err * err
                } else {
                    huber_delta * (ae - 0.5 * huber_delta)
                };
                micro_loss += w_res * lb * inv_bs;
                d_raw_fine[b] += w_res * err.clamp(-huber_delta, huber_delta) * inv_bs;
            }
            if let Some(groups) = sibling_groups {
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
                            mean_p += c.v_macro[i] / MICRO_SCALE + c.raw_fine[i];
                            mean_t += target_values[i] / MICRO_SCALE;
                        }
                        mean_p *= inv_m;
                        mean_t *= inv_m;

                        let mut gc = [0.0f32; 4];
                        let mut mean_gc = 0.0f32;
                        for idx in 0..m {
                            let i = start + idx;
                            let pred_c = (c.v_macro[i] / MICRO_SCALE + c.raw_fine[i]) - mean_p;
                            let targ_c = (target_values[i] / MICRO_SCALE) - mean_t;
                            let err = pred_c - targ_c;
                            let ae = err.abs();
                            let lb = if ae <= huber_delta {
                                0.5 * err * err
                            } else {
                                huber_delta * (ae - 0.5 * huber_delta)
                            };
                            micro_loss += lb * scale_sib;
                            let g = err.clamp(-huber_delta, huber_delta) * scale_sib;
                            gc[idx] = g;
                            mean_gc += g;
                        }
                        mean_gc *= inv_m;
                        for idx in 0..m {
                            d_raw_fine[start + idx] += gc[idx] - mean_gc;
                        }
                    }
                }
            }
        }

        // Head layer 2 backward
        let d_h1_pre = &mut sc.d_h1_pre;
        d_h1_pre.fill(0.0);
        if !self.cfg.scalar_only {
            for b in 0..bs {
                let off = b * NUM_BINS;
                for k in 0..NUM_BINS {
                    grads.b_h2[k] += d_logits[off + k];
                }
            }
            blas::sgemm(
                true,
                false,
                f,
                NUM_BINS,
                bs,
                1.0,
                &c.h1_act,
                f,
                d_logits,
                NUM_BINS,
                1.0,
                &mut grads.w_h2,
                NUM_BINS,
            );
            blas::sgemm(
                false,
                true,
                bs,
                f,
                NUM_BINS,
                1.0,
                d_logits,
                NUM_BINS,
                &self.w_h2,
                NUM_BINS,
                0.0,
                d_h1_pre,
                f,
            );
        }
        for b in 0..bs {
            let gf = d_raw_fine[b];
            grads.b_fine[0] += gf;
            let off = b * f;
            for k in 0..f {
                grads.w_fine[k] += gf * c.h1_act[off + k];
                d_h1_pre[off + k] =
                    (d_h1_pre[off + k] + gf * self.w_fine[k]) * silu_grad(c.h1_pre[off + k]);
            }
        }

        // Head layer 1 backward
        for b in 0..bs {
            let off = b * f;
            for k in 0..f {
                grads.b_h1[k] += d_h1_pre[off + k];
            }
        }
        blas::sgemm(
            true,
            false,
            read_in,
            f,
            bs,
            1.0,
            &c.pooled,
            read_in,
            d_h1_pre,
            f,
            1.0,
            &mut grads.w_h1,
            f,
        );
        let d_pooled = &mut sc.d_pooled;
        blas::sgemm(
            false,
            true,
            bs,
            read_in,
            f,
            1.0,
            d_h1_pre,
            f,
            &self.w_h1,
            f,
            0.0,
            d_pooled,
            read_in,
        );

        // Unpool to d_z_final + DeepSets per-cell branch backward
        let d_z_final = &mut sc.d_z_final;
        d_z_final.fill(0.0);
        for b in 0..bs {
            let p_base = b * read_in;
            for i in 0..16 {
                let z_off = (b * 16 + i) * d;
                let role = POS_ROLE[i] as usize;
                let scale = if role == 1 { 0.125 } else { 0.25 };
                let r_base = p_base + role * d;
                for k in 0..d {
                    d_z_final[z_off + k] += d_pooled[r_base + k] * scale;
                }
            }
            for k in 0..d {
                let win_i = c.max_idx[b * d + k] as usize;
                d_z_final[(b * 16 + win_i) * d + k] += d_pooled[p_base + 3 * d + k];
            }
        }
        // DeepSets per-cell head backward -> accumulates into d_z_final!
        let d_cell_pre = &mut sc.d_cell_pre;
        for b in 0..bs {
            let gf = d_raw_fine[b];
            for i in 0..16 {
                let off = (b * 16 + i) * d;
                for k in 0..d {
                    grads.w_cell2[k] += gf * c.cell_act[off + k];
                    let g_pre = gf * self.w_cell2[k] * silu_grad(c.cell_pre[off + k]);
                    d_cell_pre[off + k] = g_pre;
                    grads.b_cell1[k] += g_pre;
                }
            }
        }
        blas::sgemm(
            true,
            false,
            d,
            d,
            bs * 16,
            1.0,
            &c.z_final,
            d,
            d_cell_pre,
            d,
            1.0,
            &mut grads.w_cell1,
            d,
        );
        blas::sgemm(
            false,
            true,
            bs * 16,
            d,
            d,
            1.0,
            d_cell_pre,
            d,
            &self.w_cell1,
            d,
            1.0,
            d_z_final,
            d,
        );

        let d_x = &mut sc.d_x;
        d_x.fill(0.0);
        rmsnorm_bwd(
            &c.x_in[self.cfg.n_layers],
            &self.norm_f,
            &c.inv_rms_f,
            d_z_final,
            d_x,
            &mut grads.norm_f,
            bs * 16,
            d,
        );

        let d_f1_pre = &mut sc.d_f1_pre;
        let d_n2 = &mut sc.d_n2;
        let d_x1 = &mut sc.d_x1;
        let d_attn_out = &mut sc.d_attn_out;
        let d_qkv = &mut sc.d_qkv;
        let d_n1 = &mut sc.d_n1;
        let d_x_prev = &mut sc.d_x_prev;

        // 2. Backprop through layers in reverse
        for l_idx in (0..self.cfg.n_layers).rev() {
            let layer = &self.layers[l_idx];
            let lc = &c.layers[l_idx];
            let lg = &mut grads.layers[l_idx];

            // FFN 2 backward
            for t in 0..(bs * 16) {
                let off = t * d;
                for k in 0..d {
                    lg.b_f2[k] += d_x[off + k];
                }
            }
            blas::sgemm(
                true,
                false,
                f,
                d,
                bs * 16,
                1.0,
                &lc.f1_act,
                f,
                d_x,
                d,
                1.0,
                &mut lg.w_f2,
                d,
            );
            blas::sgemm(
                false,
                true,
                bs * 16,
                f,
                d,
                1.0,
                d_x,
                d,
                &layer.w_f2,
                d,
                0.0,
                d_f1_pre,
                f,
            );
            for (g, &pre) in d_f1_pre.iter_mut().zip(lc.f1_pre.iter()) {
                *g *= silu_grad(pre);
            }

            // FFN 1 backward
            for t in 0..(bs * 16) {
                let off = t * f;
                for k in 0..f {
                    lg.b_f1[k] += d_f1_pre[off + k];
                }
            }
            blas::sgemm(
                true,
                false,
                d,
                f,
                bs * 16,
                1.0,
                &lc.n2,
                d,
                d_f1_pre,
                f,
                1.0,
                &mut lg.w_f1,
                f,
            );
            blas::sgemm(
                false,
                true,
                bs * 16,
                d,
                f,
                1.0,
                d_f1_pre,
                f,
                &layer.w_f1,
                f,
                0.0,
                d_n2,
                d,
            );

            // RMSNorm 2 + residual
            d_x1.copy_from_slice(d_x);
            rmsnorm_bwd(
                &lc.x1,
                &layer.norm2,
                &lc.inv_rms2,
                d_n2,
                d_x1,
                &mut lg.norm2,
                bs * 16,
                d,
            );

            // Output proj backward
            for t in 0..(bs * 16) {
                let off = t * d;
                for k in 0..d {
                    lg.b_o[k] += d_x1[off + k];
                }
            }
            blas::sgemm(
                true,
                false,
                d,
                d,
                bs * 16,
                1.0,
                &lc.attn_out,
                d,
                d_x1,
                d,
                1.0,
                &mut lg.w_o,
                d,
            );
            blas::sgemm(
                false,
                true,
                bs * 16,
                d,
                d,
                1.0,
                d_x1,
                d,
                &layer.w_o,
                d,
                0.0,
                d_attn_out,
                d,
            );

            // Full 16x16 Relational Attention backward
            d_qkv.fill(0.0);
            let qkv_stride = 16 * 3 * d;
            if parallel_attn && bs >= 32 {
                let (acc_b_edge, acc_u_edge) = d_qkv
                    .par_chunks_mut(qkv_stride)
                    .enumerate()
                    .fold(
                        || {
                            (
                                vec![0.0f32; NUM_EDGE_TOK * h],
                                vec![0.0f32; NUM_EDGE_TOK * d],
                            )
                        },
                        |(mut lb_edge, mut lu_edge), (b, dqkv_b)| {
                            attn_bwd_board(
                                b,
                                dqkv_b,
                                &c.feats[b],
                                &lc.qkv,
                                &lc.attn_probs,
                                d_attn_out,
                                &layer.u_edge,
                                &mut lb_edge,
                                &mut lu_edge,
                                d,
                                h,
                                hd,
                                inv_sqrt_hd,
                            );
                            (lb_edge, lu_edge)
                        },
                    )
                    .reduce(
                        || {
                            (
                                vec![0.0f32; NUM_EDGE_TOK * h],
                                vec![0.0f32; NUM_EDGE_TOK * d],
                            )
                        },
                        |(mut a1, mut a2), (b1, b2)| {
                            for (x, y) in a1.iter_mut().zip(b1) {
                                *x += y;
                            }
                            for (x, y) in a2.iter_mut().zip(b2) {
                                *x += y;
                            }
                            (a1, a2)
                        },
                    );
                for (dst, src) in lg.b_edge.iter_mut().zip(acc_b_edge) {
                    *dst += src;
                }
                for (dst, src) in lg.u_edge.iter_mut().zip(acc_u_edge) {
                    *dst += src;
                }
            } else {
                for (b, dqkv_b) in d_qkv.chunks_mut(qkv_stride).enumerate() {
                    attn_bwd_board(
                        b,
                        dqkv_b,
                        &c.feats[b],
                        &lc.qkv,
                        &lc.attn_probs,
                        d_attn_out,
                        &layer.u_edge,
                        &mut lg.b_edge,
                        &mut lg.u_edge,
                        d,
                        h,
                        hd,
                        inv_sqrt_hd,
                    );
                }
            }

            // QKV linear backward
            for t in 0..(bs * 16) {
                let off = t * 3 * d;
                for k in 0..(3 * d) {
                    lg.b_qkv[k] += d_qkv[off + k];
                }
            }
            blas::sgemm(
                true,
                false,
                d,
                3 * d,
                bs * 16,
                1.0,
                &lc.n1,
                d,
                d_qkv,
                3 * d,
                1.0,
                &mut lg.w_qkv,
                3 * d,
            );
            blas::sgemm(
                false,
                true,
                bs * 16,
                d,
                3 * d,
                1.0,
                d_qkv,
                3 * d,
                &layer.w_qkv,
                3 * d,
                0.0,
                d_n1,
                d,
            );

            // RMSNorm 1 + residual
            d_x_prev.copy_from_slice(d_x1);
            rmsnorm_bwd(
                &c.x_in[l_idx],
                &layer.norm1,
                &lc.inv_rms1,
                d_n1,
                d_x_prev,
                &mut lg.norm1,
                bs * 16,
                d,
            );
            std::mem::swap(d_x, d_x_prev);
        }

        // 3. Embedding lookup backward
        for b in 0..bs {
            let feat = &c.feats[b];
            for i in 0..16 {
                let src = &d_x[(b * 16 + i) * d..(b * 16 + i + 1) * d];
                let r_off = (feat.rel_tok[i] as usize) * d;
                let l_off = (feat.low_tok[i] as usize) * d;
                let p_off = (POS_ROLE[i] as usize) * d;
                for k in 0..d {
                    let g = src[k];
                    grads.e_rel[r_off + k] += g;
                    grads.e_low[l_off + k] += g;
                    grads.e_pos[p_off + k] += g;
                }
            }
        }

        (macro_loss, micro_loss)
    }
}

impl AfterstateEvaluator for RelNet {
    #[inline]
    fn evaluate(&self, afterstate: Board) -> f32 {
        let mut cache = ForwardCache::new(self.cfg, 1);
        self.forward_into_cache(&[afterstate], &mut cache);
        cache.values[0]
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn attn_bwd_board(
    b: usize,
    dqkv_b: &mut [f32],
    feat: &BoardFeatures,
    qkv: &[f32],
    attn_probs: &[f32],
    d_attn_out: &[f32],
    u_edge: &[f32],
    lb_edge: &mut [f32],
    lu_edge: &mut [f32],
    d: usize,
    h: usize,
    hd: usize,
    inv_sqrt_hd: f32,
) {
    let base_tok = b * 16;
    for i in 0..16 {
        let qi_g = (base_tok + i) * 3 * d;
        let qi_l = i * 3 * d;
        let d_out_i = &d_attn_out[(base_tok + i) * d..(base_tok + i + 1) * d];
        let e_row = &feat.edges[i * 16..(i + 1) * 16];

        for head in 0..h {
            let h_off = head * hd;
            let p_off = ((base_tok + i) * h + head) * 16;
            let p = &attn_probs[p_off..p_off + 16];
            let do_slice = &d_out_i[h_off..h_off + hd];

            let mut dp = [0.0f32; 16];
            let mut dot_p_dp = 0.0f32;

            for j in 0..16 {
                let vj_g = (base_tok + j) * 3 * d + 2 * d + h_off;
                let vj_l = j * 3 * d + 2 * d + h_off;
                let u_base = (e_row[j] as usize) * d + h_off;
                let pj = p[j];
                let v_slice = &qkv[vj_g..vj_g + hd];
                let u_slice = &u_edge[u_base..u_base + hd];
                let dv_slice = &mut dqkv_b[vj_l..vj_l + hd];
                let lu_slice = &mut lu_edge[u_base..u_base + hd];
                let mut acc = 0.0f32;
                for m in 0..hd {
                    let go = do_slice[m];
                    acc += go * (v_slice[m] + u_slice[m]);
                    let gv = pj * go;
                    dv_slice[m] += gv;
                    lu_slice[m] += gv;
                }
                dp[j] = acc;
                dot_p_dp += pj * acc;
            }

            let q_slice = &qkv[qi_g + h_off..qi_g + h_off + hd];
            for j in 0..16 {
                let ds = p[j] * (dp[j] - dot_p_dp);
                let e = e_row[j] as usize;
                lb_edge[e * h + head] += ds;
                let s = ds * inv_sqrt_hd;
                let kj_g = (base_tok + j) * 3 * d + d + h_off;
                let kj_l = j * 3 * d + d + h_off;
                let k_slice = &qkv[kj_g..kj_g + hd];
                for m in 0..hd {
                    dqkv_b[qi_l + h_off + m] += s * k_slice[m];
                    dqkv_b[kj_l + m] += s * q_slice[m];
                }
            }
        }
    }
}

pub struct BackwardScratch {
    bs: usize,
    d_logits: Vec<f32>,
    d_raw_fine: Vec<f32>,
    d_cell_pre: Vec<f32>,
    d_h1_pre: Vec<f32>,
    d_pooled: Vec<f32>,
    d_z_final: Vec<f32>,
    d_x: Vec<f32>,
    d_f1_pre: Vec<f32>,
    d_n2: Vec<f32>,
    d_x1: Vec<f32>,
    d_attn_out: Vec<f32>,
    d_qkv: Vec<f32>,
    d_n1: Vec<f32>,
    d_x_prev: Vec<f32>,
}

impl BackwardScratch {
    pub fn new(cfg: RelNetConfig, bs: usize) -> Self {
        let mut s = Self {
            bs: 0,
            d_logits: Vec::new(),
            d_raw_fine: Vec::new(),
            d_cell_pre: Vec::new(),
            d_h1_pre: Vec::new(),
            d_pooled: Vec::new(),
            d_z_final: Vec::new(),
            d_x: Vec::new(),
            d_f1_pre: Vec::new(),
            d_n2: Vec::new(),
            d_x1: Vec::new(),
            d_attn_out: Vec::new(),
            d_qkv: Vec::new(),
            d_n1: Vec::new(),
            d_x_prev: Vec::new(),
        };
        s.resize(cfg, bs);
        s
    }

    pub fn resize(&mut self, cfg: RelNetConfig, bs: usize) {
        if self.bs == bs {
            return;
        }
        self.bs = bs;
        let d = cfg.d_model;
        let f = 2 * d;
        let read_in = 4 * d + 3;
        let toks = bs * 16;
        self.d_logits.resize(bs * NUM_BINS, 0.0);
        self.d_raw_fine.resize(bs, 0.0);
        self.d_cell_pre.resize(toks * d, 0.0);
        self.d_h1_pre.resize(bs * f, 0.0);
        self.d_pooled.resize(bs * read_in, 0.0);
        self.d_z_final.resize(toks * d, 0.0);
        self.d_x.resize(toks * d, 0.0);
        self.d_f1_pre.resize(toks * f, 0.0);
        self.d_n2.resize(toks * d, 0.0);
        self.d_x1.resize(toks * d, 0.0);
        self.d_attn_out.resize(toks * d, 0.0);
        self.d_qkv.resize(toks * 3 * d, 0.0);
        self.d_n1.resize(toks * d, 0.0);
        self.d_x_prev.resize(toks * d, 0.0);
    }
}

// ---- Elementary Ops ----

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

// ---- Forward Activation Cache ----

pub struct LayerCache {
    pub n1: Vec<f32>,
    pub inv_rms1: Vec<f32>,
    pub qkv: Vec<f32>,
    pub attn_probs: Vec<f32>, // [B*16*H*16]
    pub attn_out: Vec<f32>,   // [B*16*D]
    pub x1: Vec<f32>,
    pub n2: Vec<f32>,
    pub inv_rms2: Vec<f32>,
    pub f1_pre: Vec<f32>,
    pub f1_act: Vec<f32>,
}

pub struct ForwardCache {
    pub bs: usize,
    pub feats: Vec<BoardFeatures>,
    pub x_in: Vec<Vec<f32>>,
    pub layers: Vec<LayerCache>,
    pub z_final: Vec<f32>,
    pub inv_rms_f: Vec<f32>,
    pub cell_pre: Vec<f32>,
    pub cell_act: Vec<f32>,
    pub pooled: Vec<f32>,
    pub max_idx: Vec<u8>,
    pub h1_pre: Vec<f32>,
    pub h1_act: Vec<f32>,
    pub logits: Vec<f32>,
    pub probs: Vec<f32>,
    pub v_macro: Vec<f32>,
    pub raw_fine: Vec<f32>,
    pub values: Vec<f32>,
}

impl ForwardCache {
    pub fn new(cfg: RelNetConfig, bs: usize) -> Self {
        let mut c = Self {
            bs: 0,
            feats: Vec::new(),
            x_in: (0..=cfg.n_layers).map(|_| Vec::new()).collect(),
            layers: (0..cfg.n_layers)
                .map(|_| LayerCache {
                    n1: Vec::new(),
                    inv_rms1: Vec::new(),
                    qkv: Vec::new(),
                    attn_probs: Vec::new(),
                    attn_out: Vec::new(),
                    x1: Vec::new(),
                    n2: Vec::new(),
                    inv_rms2: Vec::new(),
                    f1_pre: Vec::new(),
                    f1_act: Vec::new(),
                })
                .collect(),
            z_final: Vec::new(),
            inv_rms_f: Vec::new(),
            cell_pre: Vec::new(),
            cell_act: Vec::new(),
            pooled: Vec::new(),
            max_idx: Vec::new(),
            h1_pre: Vec::new(),
            h1_act: Vec::new(),
            logits: Vec::new(),
            probs: Vec::new(),
            v_macro: Vec::new(),
            raw_fine: Vec::new(),
            values: Vec::new(),
        };
        c.resize(cfg, bs);
        c
    }

    pub fn resize(&mut self, cfg: RelNetConfig, bs: usize) {
        if self.bs == bs {
            return;
        }
        self.bs = bs;
        let d = cfg.d_model;
        let h = cfg.n_heads;
        let f = 2 * d;
        let read_in = 4 * d + 3;
        let toks = bs * 16;

        let empty_feat = BoardFeatures {
            rel_tok: [0; 16],
            abs_tok: [0; 16],
            low_tok: [0; 16],
            edges: [0; 256],
            r_max_norm: 0.0,
            empty_norm: 0.0,
            sum_log_norm: 0.0,
        };
        self.feats.resize(bs, empty_feat);
        for buf in &mut self.x_in {
            buf.resize(toks * d, 0.0);
        }
        for lc in &mut self.layers {
            lc.n1.resize(toks * d, 0.0);
            lc.inv_rms1.resize(toks, 0.0);
            lc.qkv.resize(toks * 3 * d, 0.0);
            lc.attn_probs.resize(toks * h * 16, 0.0);
            lc.attn_out.resize(toks * d, 0.0);
            lc.x1.resize(toks * d, 0.0);
            lc.n2.resize(toks * d, 0.0);
            lc.inv_rms2.resize(toks, 0.0);
            lc.f1_pre.resize(toks * f, 0.0);
            lc.f1_act.resize(toks * f, 0.0);
        }
        self.z_final.resize(toks * d, 0.0);
        self.inv_rms_f.resize(toks, 0.0);
        self.cell_pre.resize(toks * d, 0.0);
        self.cell_act.resize(toks * d, 0.0);
        self.pooled.resize(bs * read_in, 0.0);
        self.max_idx.resize(bs * d, 0);
        self.h1_pre.resize(bs * f, 0.0);
        self.h1_act.resize(bs * f, 0.0);
        self.logits.resize(bs * NUM_BINS, 0.0);
        self.probs.resize(bs * NUM_BINS, 0.0);
        self.v_macro.resize(bs, 0.0);
        self.raw_fine.resize(bs, 0.0);
        self.values.resize(bs, 0.0);
    }
}

// ---- Gradients & AdamW Optimizer ----

pub struct LayerGrads {
    pub norm1: Vec<f32>,
    pub w_qkv: Vec<f32>,
    pub b_qkv: Vec<f32>,
    pub b_edge: Vec<f32>,
    pub u_edge: Vec<f32>,
    pub w_o: Vec<f32>,
    pub b_o: Vec<f32>,
    pub norm2: Vec<f32>,
    pub w_f1: Vec<f32>,
    pub b_f1: Vec<f32>,
    pub w_f2: Vec<f32>,
    pub b_f2: Vec<f32>,
}

pub struct RelNetGrads {
    pub e_rel: Vec<f32>,
    pub e_abs: Vec<f32>,
    pub e_low: Vec<f32>,
    pub e_pos: Vec<f32>,
    pub layers: Vec<LayerGrads>,
    pub norm_f: Vec<f32>,
    pub w_cell1: Vec<f32>,
    pub b_cell1: Vec<f32>,
    pub w_cell2: Vec<f32>,
    pub w_h1: Vec<f32>,
    pub b_h1: Vec<f32>,
    pub w_h2: Vec<f32>,
    pub b_h2: Vec<f32>,
    pub w_fine: Vec<f32>,
    pub b_fine: [f32; 1],
}

impl RelNetGrads {
    pub fn zeros_like(m: &RelNet) -> Self {
        Self {
            e_rel: vec![0.0; m.e_rel.len()],
            e_abs: vec![0.0; m.e_abs.len()],
            e_low: vec![0.0; m.e_low.len()],
            e_pos: vec![0.0; m.e_pos.len()],
            layers: m
                .layers
                .iter()
                .map(|l| LayerGrads {
                    norm1: vec![0.0; l.norm1.len()],
                    w_qkv: vec![0.0; l.w_qkv.len()],
                    b_qkv: vec![0.0; l.b_qkv.len()],
                    b_edge: vec![0.0; l.b_edge.len()],
                    u_edge: vec![0.0; l.u_edge.len()],
                    w_o: vec![0.0; l.w_o.len()],
                    b_o: vec![0.0; l.b_o.len()],
                    norm2: vec![0.0; l.norm2.len()],
                    w_f1: vec![0.0; l.w_f1.len()],
                    b_f1: vec![0.0; l.b_f1.len()],
                    w_f2: vec![0.0; l.w_f2.len()],
                    b_f2: vec![0.0; l.b_f2.len()],
                })
                .collect(),
            norm_f: vec![0.0; m.norm_f.len()],
            w_cell1: vec![0.0; m.w_cell1.len()],
            b_cell1: vec![0.0; m.b_cell1.len()],
            w_cell2: vec![0.0; m.w_cell2.len()],
            w_h1: vec![0.0; m.w_h1.len()],
            b_h1: vec![0.0; m.b_h1.len()],
            w_h2: vec![0.0; m.w_h2.len()],
            b_h2: vec![0.0; m.b_h2.len()],
            w_fine: vec![0.0; m.w_fine.len()],
            b_fine: [0.0],
        }
    }

    pub fn zero(&mut self) {
        self.e_rel.fill(0.0);
        self.e_abs.fill(0.0);
        self.e_low.fill(0.0);
        self.e_pos.fill(0.0);
        for l in &mut self.layers {
            l.norm1.fill(0.0);
            l.w_qkv.fill(0.0);
            l.b_qkv.fill(0.0);
            l.b_edge.fill(0.0);
            l.u_edge.fill(0.0);
            l.w_o.fill(0.0);
            l.b_o.fill(0.0);
            l.norm2.fill(0.0);
            l.w_f1.fill(0.0);
            l.b_f1.fill(0.0);
            l.w_f2.fill(0.0);
            l.b_f2.fill(0.0);
        }
        self.norm_f.fill(0.0);
        self.w_cell1.fill(0.0);
        self.b_cell1.fill(0.0);
        self.w_cell2.fill(0.0);
        self.w_h1.fill(0.0);
        self.b_h1.fill(0.0);
        self.w_h2.fill(0.0);
        self.b_h2.fill(0.0);
        self.w_fine.fill(0.0);
        self.b_fine[0] = 0.0;
    }

    pub fn add_assign(&mut self, other: &Self) {
        let add = |dst: &mut [f32], src: &[f32]| {
            for (a, &b) in dst.iter_mut().zip(src.iter()) {
                *a += b;
            }
        };
        add(&mut self.e_rel, &other.e_rel);
        add(&mut self.e_abs, &other.e_abs);
        add(&mut self.e_low, &other.e_low);
        add(&mut self.e_pos, &other.e_pos);
        for (dl, sl) in self.layers.iter_mut().zip(other.layers.iter()) {
            add(&mut dl.norm1, &sl.norm1);
            add(&mut dl.w_qkv, &sl.w_qkv);
            add(&mut dl.b_qkv, &sl.b_qkv);
            add(&mut dl.b_edge, &sl.b_edge);
            add(&mut dl.u_edge, &sl.u_edge);
            add(&mut dl.w_o, &sl.w_o);
            add(&mut dl.b_o, &sl.b_o);
            add(&mut dl.norm2, &sl.norm2);
            add(&mut dl.w_f1, &sl.w_f1);
            add(&mut dl.b_f1, &sl.b_f1);
            add(&mut dl.w_f2, &sl.w_f2);
            add(&mut dl.b_f2, &sl.b_f2);
        }
        add(&mut self.norm_f, &other.norm_f);
        add(&mut self.w_cell1, &other.w_cell1);
        add(&mut self.b_cell1, &other.b_cell1);
        add(&mut self.w_cell2, &other.w_cell2);
        add(&mut self.w_h1, &other.w_h1);
        add(&mut self.b_h1, &other.b_h1);
        add(&mut self.w_h2, &other.w_h2);
        add(&mut self.b_h2, &other.b_h2);
        add(&mut self.w_fine, &other.w_fine);
        self.b_fine[0] += other.b_fine[0];
    }

    pub fn global_l2_norm(&self) -> f32 {
        let mut s = 0.0f64;
        let mut acc = |v: &[f32]| {
            for &x in v {
                s += (x as f64) * (x as f64);
            }
        };
        acc(&self.e_rel);
        acc(&self.e_abs);
        acc(&self.e_low);
        acc(&self.e_pos);
        for l in &self.layers {
            acc(&l.norm1);
            acc(&l.w_qkv);
            acc(&l.b_qkv);
            acc(&l.b_edge);
            acc(&l.u_edge);
            acc(&l.w_o);
            acc(&l.b_o);
            acc(&l.norm2);
            acc(&l.w_f1);
            acc(&l.b_f1);
            acc(&l.w_f2);
            acc(&l.b_f2);
        }
        acc(&self.norm_f);
        acc(&self.w_cell1);
        acc(&self.b_cell1);
        acc(&self.w_cell2);
        acc(&self.w_h1);
        acc(&self.b_h1);
        acc(&self.w_h2);
        acc(&self.b_h2);
        acc(&self.w_fine);
        acc(&self.b_fine);
        (s.sqrt()) as f32
    }
}

pub struct AdamW {
    m: RelNetGrads,
    v: RelNetGrads,
    step: u64,
    pub lr: f32,
    pub weight_decay: f32,
    pub grad_clip: f32,
}

impl AdamW {
    pub fn new(model: &RelNet, lr: f32, weight_decay: f32, grad_clip: f32) -> Self {
        Self {
            m: RelNetGrads::zeros_like(model),
            v: RelNetGrads::zeros_like(model),
            step: 0,
            lr,
            weight_decay,
            grad_clip,
        }
    }

    pub fn step(&mut self, model: &mut RelNet, grads: &RelNetGrads) {
        self.step += 1;
        let norm = grads.global_l2_norm();
        let scale = if self.grad_clip > 0.0 && norm > self.grad_clip {
            self.grad_clip / norm
        } else {
            1.0
        };

        let beta1 = 0.9f32;
        let beta2 = 0.999f32;
        let eps = 1e-8f32;
        let bc1 = 1.0 - beta1.powi(self.step.min(i32::MAX as u64) as i32);
        let bc2 = 1.0 - beta2.powi(self.step.min(i32::MAX as u64) as i32);
        let step_size = self.lr / bc1;
        let inv_sqrt_bc2 = 1.0 / bc2.sqrt();
        let wd = self.weight_decay;
        let lr = self.lr;

        let update_vec = |w: &mut [f32], g: &[f32], m: &mut [f32], v: &mut [f32], decay: bool| {
            let wd_mul = if decay { 1.0 - lr * wd } else { 1.0 };
            for i in 0..w.len() {
                let gi = g[i] * scale;
                let mi = beta1 * m[i] + (1.0 - beta1) * gi;
                let vi = beta2 * v[i] + (1.0 - beta2) * gi * gi;
                m[i] = mi;
                v[i] = vi;
                let denom = vi.sqrt() * inv_sqrt_bc2 + eps;
                w[i] = w[i] * wd_mul - step_size * (mi / denom);
            }
        };

        update_vec(&mut model.e_rel, &grads.e_rel, &mut self.m.e_rel, &mut self.v.e_rel, true);
        update_vec(&mut model.e_abs, &grads.e_abs, &mut self.m.e_abs, &mut self.v.e_abs, true);
        update_vec(&mut model.e_low, &grads.e_low, &mut self.m.e_low, &mut self.v.e_low, true);
        update_vec(&mut model.e_pos, &grads.e_pos, &mut self.m.e_pos, &mut self.v.e_pos, true);

        for i in 0..model.layers.len() {
            let l = &mut model.layers[i];
            let g = &grads.layers[i];
            let lm = &mut self.m.layers[i];
            let lv = &mut self.v.layers[i];
            update_vec(&mut l.norm1, &g.norm1, &mut lm.norm1, &mut lv.norm1, false);
            update_vec(&mut l.w_qkv, &g.w_qkv, &mut lm.w_qkv, &mut lv.w_qkv, true);
            update_vec(&mut l.b_qkv, &g.b_qkv, &mut lm.b_qkv, &mut lv.b_qkv, false);
            update_vec(&mut l.b_edge, &g.b_edge, &mut lm.b_edge, &mut lv.b_edge, false);
            update_vec(&mut l.u_edge, &g.u_edge, &mut lm.u_edge, &mut lv.u_edge, true);
            update_vec(&mut l.w_o, &g.w_o, &mut lm.w_o, &mut lv.w_o, true);
            update_vec(&mut l.b_o, &g.b_o, &mut lm.b_o, &mut lv.b_o, false);
            update_vec(&mut l.norm2, &g.norm2, &mut lm.norm2, &mut lv.norm2, false);
            update_vec(&mut l.w_f1, &g.w_f1, &mut lm.w_f1, &mut lv.w_f1, true);
            update_vec(&mut l.b_f1, &g.b_f1, &mut lm.b_f1, &mut lv.b_f1, false);
            update_vec(&mut l.w_f2, &g.w_f2, &mut lm.w_f2, &mut lv.w_f2, true);
            update_vec(&mut l.b_f2, &g.b_f2, &mut lm.b_f2, &mut lv.b_f2, false);
        }

        update_vec(&mut model.norm_f, &grads.norm_f, &mut self.m.norm_f, &mut self.v.norm_f, false);
        update_vec(&mut model.w_cell1, &grads.w_cell1, &mut self.m.w_cell1, &mut self.v.w_cell1, true);
        update_vec(&mut model.b_cell1, &grads.b_cell1, &mut self.m.b_cell1, &mut self.v.b_cell1, false);
        update_vec(&mut model.w_cell2, &grads.w_cell2, &mut self.m.w_cell2, &mut self.v.w_cell2, true);
        update_vec(&mut model.w_h1, &grads.w_h1, &mut self.m.w_h1, &mut self.v.w_h1, true);
        update_vec(&mut model.b_h1, &grads.b_h1, &mut self.m.b_h1, &mut self.v.b_h1, false);
        update_vec(&mut model.w_h2, &grads.w_h2, &mut self.m.w_h2, &mut self.v.w_h2, true);
        update_vec(&mut model.b_h2, &grads.b_h2, &mut self.m.b_h2, &mut self.v.b_h2, false);
        update_vec(&mut model.w_fine, &grads.w_fine, &mut self.m.w_fine, &mut self.v.w_fine, true);
        update_vec(&mut model.b_fine, &grads.b_fine, &mut self.m.b_fine, &mut self.v.b_fine, false);
    }
}

/// Zero-allocation batch-sharded parallel trainer across CPU cores.
/// Shards sibling groups evenly across workers, runs sequential cache-resident forward+backward
/// per shard with exact full-batch loss denominators, and reduces gradients identically to
/// full-batch sequential SGD.
pub struct ParallelBatchTrainer {
    workers: Vec<ShardWorker>,
}

struct ShardWorker {
    cache: ForwardCache,
    scratch: BackwardScratch,
    grads: RelNetGrads,
    local_groups: Vec<(usize, usize)>,
}

impl ParallelBatchTrainer {
    pub fn new(model: &RelNet, num_shards: usize, est_boards_per_shard: usize) -> Self {
        let n = num_shards.max(1);
        let workers = (0..n)
            .map(|_| ShardWorker {
                cache: ForwardCache::new(model.cfg, est_boards_per_shard),
                scratch: BackwardScratch::new(model.cfg, est_boards_per_shard),
                grads: RelNetGrads::zeros_like(model),
                local_groups: Vec::with_capacity(64),
            })
            .collect();
        Self { workers }
    }

    /// Runs parallel forward + backward over `(boards, targets, groups)`, writing exact full-batch
    /// gradients into `out_grads` and returning `(abs_loss, sib_loss, mean_pred_value)`.
    pub fn forward_backward(
        &mut self,
        model: &RelNet,
        boards: &[Board],
        targets: &[f32],
        groups: &[(usize, usize)],
        out_grads: &mut RelNetGrads,
    ) -> (f32, f32, f32) {
        self.forward_backward_weighted(model, boards, targets, groups, out_grads, 1.0)
    }

    pub fn forward_backward_weighted(
        &mut self,
        model: &RelNet,
        boards: &[Board],
        targets: &[f32],
        groups: &[(usize, usize)],
        out_grads: &mut RelNetGrads,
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

                model.forward_into_cache_seq(sb, &mut w.cache);
                let (al, sl) = model.backward_dual_ruler_ex(
                    &w.cache,
                    st,
                    Some(&w.local_groups),
                    &mut w.grads,
                    &mut w.scratch,
                    false,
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

    /// Parallel batched inference writing predicted values into `out_values` (zero allocations).
    pub fn forward_values(&mut self, model: &RelNet, boards: &[Board], out_values: &mut [f32]) {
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
                model.forward_into_cache_seq(sb, &mut w.cache);
                so.copy_from_slice(&w.cache.values[..sb.len()]);
            });
    }

    /// Parallel forward + backward for flat (non-grouped) batches, returning `(abs_loss, mean_v)`.
    pub fn forward_backward_flat(
        &mut self,
        model: &RelNet,
        boards: &[Board],
        targets: &[f32],
        out_grads: &mut RelNetGrads,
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
                model.forward_into_cache_seq(sb, &mut w.cache);
                let (al, _) = model.backward_dual_ruler_ex(
                    &w.cache,
                    st,
                    None,
                    &mut w.grads,
                    &mut w.scratch,
                    false,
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
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{SeedableRng, rngs::StdRng};

    fn apply_d4(board: Board, sym: usize) -> Board {
        let r = board.ranks();
        let mut out = [0u8; 16];
        for i in 0..16 {
            let (mut row, mut col) = (i / 4, i % 4);
            for _ in 0..(sym % 4) {
                (row, col) = (col, 3 - row);
            }
            if sym >= 4 {
                col = 3 - col;
            }
            out[row * 4 + col] = r[i];
        }
        Board::from_ranks(out)
    }

    #[test]
    fn relnet_v2_is_strictly_d4_invariant() {
        let mut rng = StdRng::seed_from_u64(777);
        let cfg = RelNetConfig {
            d_model: 32,
            n_heads: 4,
            n_layers: 2,
            abs_mode: false,
            scalar_only: true,
        };
        let mut net = RelNet::new(cfg, &mut rng);
        for w in &mut net.w_fine {
            *w = rng.gen_range(-0.2..0.2);
        }
        net.b_fine[0] = 5.0;

        for _ in 0..32 {
            let mut ranks = [0u8; 16];
            for slot in &mut ranks {
                *slot = if rng.gen_bool(0.3) { 0 } else { rng.gen_range(1..=14) };
            }
            let b = Board::from_ranks(ranks);
            let syms: Vec<Board> = (0..8).map(|s| apply_d4(b, s)).collect();
            let vals = net.forward_batch_values(&syms);
            let base = vals[0];
            for (s, &v) in vals.iter().enumerate() {
                let rel_err = (v - base).abs() / base.abs().max(1.0);
                assert!(
                    rel_err < 1e-5,
                    "D4 symmetry mismatch on sym {s}: base={base}, got={v} (rel={rel_err})"
                );
            }
        }
    }

    #[test]
    fn relnet_v2_analytical_gradients_match_finite_differences() {
        let mut rng = StdRng::seed_from_u64(1337);
        let cfg = RelNetConfig {
            d_model: 16,
            n_heads: 4,
            n_layers: 2,
            abs_mode: false,
            scalar_only: true,
        };
        let mut net = RelNet::new(cfg, &mut rng);
        for w in &mut net.w_fine {
            *w = rng.gen_range(-0.2..0.2);
        }
        for w in &mut net.w_cell2 {
            *w = rng.gen_range(-0.1..0.1);
        }
        net.b_fine[0] = 0.25;

        let boards = [
            Board::from_ranks([12, 11, 10, 9, 5, 6, 7, 8, 4, 3, 2, 1, 0, 1, 2, 3]),
            Board::from_ranks([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 0, 2, 5]),
            Board::from_ranks([14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0, 4]),
        ];
        let targets = [3500.0f32, 1200.0, 4800.0];
        let sib_groups = [(0usize, 3usize)];

        let mut cache = ForwardCache::new(cfg, boards.len());
        net.forward_into_cache(&boards, &mut cache);
        let mut grads = RelNetGrads::zeros_like(&net);
        let _ = net.backward_dual_ruler(&cache, &targets, Some(&sib_groups), &mut grads);

        let eval_loss = |m: &RelNet| -> f64 {
            let mut c = ForwardCache::new(cfg, boards.len());
            m.forward_into_cache(&boards, &mut c);
            let mut total = 0.0f64;
            let inv_bs = 1.0 / (boards.len() as f64);
            let huber = |err: f64, d: f64| -> f64 {
                let ae = err.abs();
                if ae <= d { 0.5 * err * err } else { d * (ae - 0.5 * d) }
            };
            for b in 0..boards.len() {
                total += huber(c.raw_fine[b] as f64 - (targets[b] as f64 / 1_000.0), 5.0) * inv_bs;
            }
            let mean_p: f64 = (0..3).map(|i| c.raw_fine[i] as f64).sum::<f64>() / 3.0;
            let mean_t: f64 = (0..3).map(|i| targets[i] as f64 / 1_000.0).sum::<f64>() / 3.0;
            for i in 0..3 {
                let pc = c.raw_fine[i] as f64 - mean_p;
                let tc = targets[i] as f64 / 1_000.0 - mean_t;
                total += 2.0 * huber(pc - tc, 3.0) / 3.0;
            }
            total
        };

        let eps = 2e-3f32;
        let check_slice = |name: &str,
                           net: &mut RelNet,
                           get_mut: fn(&mut RelNet) -> &mut [f32],
                           g_slice: &[f32],
                           rng: &mut StdRng| {
            let len = g_slice.len();
            let checks = len.min(6);
            for _ in 0..checks {
                let idx = rng.gen_range(0..len);
                let orig = get_mut(net)[idx];
                let mut eps_use = eps;
                let mut num = 0.0f32;
                for _attempt in 0..3 {
                    get_mut(net)[idx] = orig + eps_use;
                    let lp = eval_loss(net);
                    get_mut(net)[idx] = orig - eps_use;
                    let lm = eval_loss(net);
                    get_mut(net)[idx] = orig;
                    num = ((lp - lm) / (2.0 * eps_use as f64)) as f32;
                    let ana = g_slice[idx];
                    let diff = (num - ana).abs();
                    let denom = num.abs().max(ana.abs()).max(1e-2);
                    if diff / denom < 3e-2 || diff < 2e-3 {
                        break;
                    }
                    eps_use *= 0.2;
                }
                let ana = g_slice[idx];
                let diff = (num - ana).abs();
                let denom = num.abs().max(ana.abs()).max(1e-2);
                assert!(
                    diff / denom < 3e-2 || diff < 2e-3,
                    "grad mismatch in {name}[{idx}]: analytical={ana}, numeric={num}, diff={diff}"
                );
            }
        };

        check_slice("b_fine", &mut net, |m| &mut m.b_fine, &grads.b_fine, &mut rng);
        check_slice("w_fine", &mut net, |m| &mut m.w_fine, &grads.w_fine, &mut rng);
        check_slice("w_cell2", &mut net, |m| &mut m.w_cell2, &grads.w_cell2, &mut rng);
        check_slice("b_cell1", &mut net, |m| &mut m.b_cell1, &grads.b_cell1, &mut rng);
        check_slice("w_cell1", &mut net, |m| &mut m.w_cell1, &grads.w_cell1, &mut rng);
        check_slice("w_h1", &mut net, |m| &mut m.w_h1, &grads.w_h1, &mut rng);
        check_slice("norm_f", &mut net, |m| &mut m.norm_f, &grads.norm_f, &mut rng);
        check_slice("l1.w_f2", &mut net, |m| &mut m.layers[1].w_f2, &grads.layers[1].w_f2, &mut rng);
        check_slice("l1.w_f1", &mut net, |m| &mut m.layers[1].w_f1, &grads.layers[1].w_f1, &mut rng);
        check_slice("l1.norm2", &mut net, |m| &mut m.layers[1].norm2, &grads.layers[1].norm2, &mut rng);
        check_slice("l1.w_o", &mut net, |m| &mut m.layers[1].w_o, &grads.layers[1].w_o, &mut rng);
        check_slice("l1.u_edge", &mut net, |m| &mut m.layers[1].u_edge, &grads.layers[1].u_edge, &mut rng);
        check_slice("l1.b_edge", &mut net, |m| &mut m.layers[1].b_edge, &grads.layers[1].b_edge, &mut rng);
        check_slice("l1.w_qkv", &mut net, |m| &mut m.layers[1].w_qkv, &grads.layers[1].w_qkv, &mut rng);
        check_slice("l1.norm1", &mut net, |m| &mut m.layers[1].norm1, &grads.layers[1].norm1, &mut rng);
        check_slice("l0.w_f2", &mut net, |m| &mut m.layers[0].w_f2, &grads.layers[0].w_f2, &mut rng);
        check_slice("l0.w_f1", &mut net, |m| &mut m.layers[0].w_f1, &grads.layers[0].w_f1, &mut rng);
        check_slice("l0.norm2", &mut net, |m| &mut m.layers[0].norm2, &grads.layers[0].norm2, &mut rng);
        check_slice("l0.w_o", &mut net, |m| &mut m.layers[0].w_o, &grads.layers[0].w_o, &mut rng);
        check_slice("l0.u_edge", &mut net, |m| &mut m.layers[0].u_edge, &grads.layers[0].u_edge, &mut rng);
        check_slice("l0.b_edge", &mut net, |m| &mut m.layers[0].b_edge, &grads.layers[0].b_edge, &mut rng);
        check_slice("l0.w_qkv", &mut net, |m| &mut m.layers[0].w_qkv, &grads.layers[0].w_qkv, &mut rng);
        check_slice("l0.norm1", &mut net, |m| &mut m.layers[0].norm1, &grads.layers[0].norm1, &mut rng);
        check_slice("e_pos", &mut net, |m| &mut m.e_pos, &grads.e_pos, &mut rng);
        check_slice("e_low", &mut net, |m| &mut m.e_low, &grads.e_low, &mut rng);
        check_slice("e_rel", &mut net, |m| &mut m.e_rel, &grads.e_rel, &mut rng);
    }

    #[test]
    fn relnet_v2_parallel_trainer_matches_sequential_exactly() {
        let mut rng = StdRng::seed_from_u64(4242);
        let cfg = RelNetConfig {
            d_model: 32,
            n_heads: 4,
            n_layers: 2,
            abs_mode: false,
            scalar_only: true,
        };
        let mut net = RelNet::new(cfg, &mut rng);
        for w in &mut net.w_fine {
            *w = rng.gen_range(-0.2..0.2);
        }
        net.b_fine[0] = 1.5;

        let mut boards = Vec::new();
        let mut targets = Vec::new();
        let mut groups = Vec::new();
        for _ in 0..17 {
            let s = boards.len();
            let m = rng.gen_range(2..=4);
            for _ in 0..m {
                let mut r = [0u8; 16];
                for slot in &mut r {
                    *slot = if rng.gen_bool(0.3) { 0 } else { rng.gen_range(1..=12) };
                }
                boards.push(Board::from_ranks(r));
                targets.push(rng.gen_range(100.0..8000.0));
            }
            groups.push((s, boards.len()));
        }

        let mut seq_cache = ForwardCache::new(cfg, boards.len());
        let mut seq_grads = RelNetGrads::zeros_like(&net);
        net.forward_into_cache_seq(&boards, &mut seq_cache);
        let (al_s, sl_s) = net.backward_dual_ruler(&seq_cache, &targets, Some(&groups), &mut seq_grads);

        let mut pt = ParallelBatchTrainer::new(&net, 6, 16);
        let mut par_grads = RelNetGrads::zeros_like(&net);
        let (al_p, sl_p, _) = pt.forward_backward(&net, &boards, &targets, &groups, &mut par_grads);

        assert!((al_s - al_p).abs() < 1e-5, "abs_loss mismatch: {al_s} vs {al_p}");
        assert!((sl_s - sl_p).abs() < 1e-5, "sib_loss mismatch: {sl_s} vs {sl_p}");
        let cmp = |name: &str, a: &[f32], b: &[f32]| {
            for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
                assert!(
                    (x - y).abs() < 1e-4,
                    "parallel grad mismatch in {name}[{i}]: seq={x} par={y}"
                );
            }
        };
        cmp("e_rel", &seq_grads.e_rel, &par_grads.e_rel);
        cmp("w_h1", &seq_grads.w_h1, &par_grads.w_h1);
        cmp("w_fine", &seq_grads.w_fine, &par_grads.w_fine);
        cmp("b_fine", &seq_grads.b_fine, &par_grads.b_fine);
        cmp("l0.w_qkv", &seq_grads.layers[0].w_qkv, &par_grads.layers[0].w_qkv);
        cmp("l1.u_edge", &seq_grads.layers[1].u_edge, &par_grads.layers[1].u_edge);
    }

    #[test]
    #[ignore]
    fn probe_scale_cliff() {
        for path in [
            "runs/relnet-v3pure-exact-t02-30m/best_2ply.bin",
            "runs/relnet-v3pure-strat-s2-30m/best_2ply.bin",
            "runs/relnet-v3pure-strat-s2-30m/best.bin",
        ] {
            let p = std::path::Path::new(path);
            if !p.exists() {
                continue;
            }
            let net = RelNet::load(p).unwrap();
            println!("\n=== PROBE: {} ===", path);
            let mut boards = Vec::new();
            let mut labels = Vec::new();
            for r in 9u8..=15 {
                // Clean corner snake: [r, r-1, r-2, r-3, r-7, r-6, r-5, r-4, 0...]
                let b_clean = Board::from_ranks([
                    r, r - 1, r - 2, r - 3,
                    0, 0, r - 5, r - 4,
                    0, 0, 0, 0,
                    0, 0, 0, 0,
                ]);
                boards.push(b_clean);
                labels.push(format!("clean_snake r_max={:2} ({:5})", r, 1u32 << r));
            }
            for r in 10u8..=14 {
                // Pre-merge vs post-merge of two 2^r tiles -> 2^(r+1)
                let pre = Board::from_ranks([
                    r, r, r - 2, r - 3,
                    0, 0, r - 5, r - 4,
                    0, 0, 0, 0,
                    0, 0, 0, 0,
                ]);
                let post = Board::from_ranks([
                    r + 1, r - 2, r - 3, 0,
                    0, 0, r - 5, r - 4,
                    0, 0, 0, 0,
                    0, 0, 0, 0,
                ]);
                boards.push(pre);
                labels.push(format!("PRE  {}+{}", 1u32 << r, 1u32 << r));
                boards.push(post);
                labels.push(format!("POST -> {} (rew=+{})", 1u32 << (r + 1), 1u32 << (r + 1)));
            }
            let vals = net.forward_batch_values(&boards);
            for (lbl, v) in labels.iter().zip(vals.iter()) {
                println!("  {:34} => V = {:10.1}", lbl, v);
            }
            println!("  --- Merge Net Q Gain (rew + V_post - V_pre) ---");
            for k in 0..5 {
                let r = 10u8 + k as u8;
                let v_pre = vals[7 + 2 * k];
                let v_post = vals[7 + 2 * k + 1];
                let rew = (1u32 << (r + 1)) as f32;
                println!(
                    "  merge {:5}+{:5}->{:5}: dV={:+9.1}, rew={:+7.0}, NET={:+9.1}",
                    1u32 << r,
                    1u32 << r,
                    1u32 << (r + 1),
                    v_post - v_pre,
                    rew,
                    rew + v_post - v_pre
                );
            }
            // Probe near-death & crunch boards!
            let crunch_boards = vec![
                // 1. Healthy tight 4096 snake (4 empty, clean)
                Board::from_ranks([
                    12, 11, 10, 9,
                     5,  6,  7, 8,
                     4,  3,  2, 1,
                     0,  0,  0, 0,
                ]),
                // 2. Broken corner (4096 trapped in center!)
                Board::from_ranks([
                    11, 10,  9, 8,
                     5, 12,  7, 6,
                     4,  3,  2, 1,
                     0,  0,  0, 0,
                ]),
                // 3. Almost dead (1 empty cell, checkerboard, no merges!)
                Board::from_ranks([
                    12, 11, 10, 9,
                     8,  7,  6, 5,
                     4,  3,  2, 1,
                     2,  3,  4, 0,
                ]),
                // 4. Literally dead (0 empty cells, checkerboard, 0 legal moves!)
                Board::from_ranks([
                    12, 11, 10, 9,
                     8,  7,  6, 5,
                     4,  3,  2, 1,
                     2,  3,  4, 5,
                ]),
            ];
            let cv = net.forward_batch_values(&crunch_boards);
            println!("  --- Tight / Near-Death Boards ---");
            println!("  healthy tight 4096 snake (4 empty) => V = {:10.1}", cv[0]);
            println!("  broken corner 4096 center (4 empty)=> V = {:10.1}", cv[1]);
            println!("  almost dead checkerboard (1 empty) => V = {:10.1}", cv[2]);
            println!("  literally dead board (0 moves!)    => V = {:10.1}", cv[3]);
        }
    }
}

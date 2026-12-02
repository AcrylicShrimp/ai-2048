//! High-performance D4-symmetric N-tuple value networks with Fixed LR, TC,
//! Decayed TC, and lazy Multi-Stage Weight Promotion.

use crate::engine::Board;
use crate::search::AfterstateEvaluator;
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::{BufReader, BufWriter, Write};
use std::path::Path;

pub const ENTRIES_PER_TABLE: usize = 1 << 24; // 16^6

/// Yeh et al. (2016) 4 x 6-tuple layout (32 D4-symmetric lookups).
pub const YEH4_PATTERNS: [[usize; 6]; 4] = [
    [0, 4, 8, 12, 9, 13],
    [1, 5, 9, 13, 10, 14],
    [1, 5, 9, 2, 6, 10],
    [2, 6, 10, 3, 7, 11],
];

/// Matsuzaki-style 8 x 6-tuple layout (64 D4-symmetric lookups).
pub const MATSUZAKI8_PATTERNS: [[usize; 6]; 8] = [
    [0, 1, 2, 3, 4, 5],
    [4, 5, 6, 7, 8, 9],
    [0, 1, 2, 4, 5, 6],
    [4, 5, 6, 8, 9, 10],
    [0, 1, 2, 3, 5, 6],
    [4, 5, 6, 7, 9, 10],
    [0, 1, 2, 4, 5, 8],
    [0, 1, 4, 5, 6, 9],
];

const fn build_d4_maps<const N: usize, const V: usize>(pat: [[usize; 6]; N]) -> [[usize; 6]; V] {
    let mut m = [[0usize; 6]; V];
    let mut i = 0;
    while i < V {
        let mut j = 0;
        while j < 6 {
            let k = pat[i / 8][j];
            let (mut r, mut c) = (k / 4, k % 4);
            let mut turn = 0;
            while turn < i % 4 {
                (r, c) = (c, 3 - r);
                turn += 1;
            }
            if i % 8 >= 4 {
                c = 3 - c;
            }
            m[i][j] = r * 4 + c;
            j += 1;
        }
        i += 1;
    }
    m
}

const YEH4_MAP: [[usize; 6]; 32] = build_d4_maps::<4, 32>(YEH4_PATTERNS);
const MATSUZAKI8_MAP: [[usize; 6]; 64] = build_d4_maps::<8, 64>(MATSUZAKI8_PATTERNS);

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
const fn build_neon_selectors<const V: usize, const G: usize>(
    map: &[[usize; 6]; V],
    high: usize,
) -> [[u8; 16]; G] {
    let mut m = [[255u8; 16]; G];
    let mut i = 0;
    while i < V {
        let mut byte = 0;
        while byte < 3 {
            m[i / 4][(i % 4) * 4 + byte] = map[i][5 - 2 * byte - high] as u8;
            byte += 1;
        }
        i += 1;
    }
    m
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
const YEH4_HI: [[u8; 16]; 8] = build_neon_selectors::<32, 8>(&YEH4_MAP, 1);
#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
const YEH4_LO: [[u8; 16]; 8] = build_neon_selectors::<32, 8>(&YEH4_MAP, 0);

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
const MAT8_HI: [[u8; 16]; 16] = build_neon_selectors::<64, 16>(&MATSUZAKI8_MAP, 1);
#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
const MAT8_LO: [[u8; 16]; 16] = build_neon_selectors::<64, 16>(&MATSUZAKI8_MAP, 0);

#[inline(always)]
fn extract_scalar<const V: usize>(r: [u8; 16], map: &[[usize; 6]; V]) -> [u32; V] {
    let mut out = [0u32; V];
    for i in 0..V {
        let p = &map[i];
        let id = ((i as u32 / 8) << 24)
            | ((r[p[0]] as u32) << 20)
            | ((r[p[1]] as u32) << 16)
            | ((r[p[2]] as u32) << 12)
            | ((r[p[3]] as u32) << 8)
            | ((r[p[4]] as u32) << 4)
            | (r[p[5]] as u32);
        out[i] = id;
    }
    out
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[inline(always)]
fn extract_neon<const V: usize, const G: usize>(
    board: Board,
    hi_sel: &[[u8; 16]; G],
    lo_sel: &[[u8; 16]; G],
) -> [u32; V] {
    use std::arch::aarch64::*;
    let mut out = [0u32; V];
    unsafe {
        // Unpack 64-bit board (8 bytes = 16 nibbles) into 16 rank bytes in one NEON register.
        let raw = vreinterpret_u8_u64(vdup_n_u64(board.0));
        let mask = vdup_n_u8(0x0F);
        let lo_nib = vand_u8(raw, mask);
        let hi_nib = vshr_n_u8::<4>(raw);
        let v = vcombine_u8(vzip1_u8(lo_nib, hi_nib), vzip2_u8(lo_nib, hi_nib));

        for g in 0..G {
            let hi = vqtbl1q_u8(v, vld1q_u8(hi_sel[g].as_ptr()));
            let lo = vqtbl1q_u8(v, vld1q_u8(lo_sel[g].as_ptr()));
            let ids = vreinterpretq_u32_u8(vorrq_u8(vshlq_n_u8::<4>(hi), lo));
            let table_bits = vdupq_n_u32(((g / 2) as u32) << 24);
            vst1q_u32(out.as_mut_ptr().add(g * 4), vorrq_u32(ids, table_bits));
        }
    }
    out
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum LayoutKind {
    Yeh4,
    Matsuzaki8,
}

impl LayoutKind {
    pub fn num_tables(self) -> usize {
        match self {
            Self::Yeh4 => 4,
            Self::Matsuzaki8 => 8,
        }
    }

    pub fn num_views(self) -> usize {
        self.num_tables() * 8
    }

    pub fn total_entries(self) -> usize {
        self.num_tables() * ENTRIES_PER_TABLE
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum OptimizerKind {
    /// Fixed total step size `lr` split evenly across active features (`lr / num_views`).
    Fixed { lr: f32 },
    /// Standard Temporal Coherence: per-entry step `(beta / num_views) * |E_i| / A_i`.
    Tc { beta: f32 },
    /// Exponentially Decayed TC: prevents plasticity loss in long continual training.
    DecayedTc { beta: f32, decay: f32 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum StageScheme {
    /// Single table across the entire game.
    Single,
    /// Monotonic tile-sum stages: `stage = (tile_sum / step).min(count - 1)`.
    SumStep { step: u32, count: usize },
}

impl StageScheme {
    pub fn num_stages(self) -> usize {
        match self {
            Self::Single => 1,
            Self::SumStep { count, .. } => count.max(1),
        }
    }

    #[inline(always)]
    pub fn stage_of(self, board: Board) -> usize {
        match self {
            Self::Single => 0,
            Self::SumStep { step, count } => {
                ((board.tile_sum() / step) as usize).min(count.saturating_sub(1))
            }
        }
    }
}

struct StageData {
    /// Flat weight table of length `layout.total_entries()`.
    w: Vec<f32>,
    /// Optional TC accumulators `(E_i, A_i)` per entry (allocated only for TC/DecayedTc).
    tc: Vec<[f32; 2]>,
    /// Whether this stage has been initialized (either stage 0 or promoted from `s - 1`).
    promoted: bool,
    /// Number of TD updates applied to this stage.
    updates: u64,
    /// Moves observed in this stage prior to promotion.
    pending_visits: u64,
}

pub struct NTupleModel {
    pub layout: LayoutKind,
    pub stages_scheme: StageScheme,
    pub optimizer: OptimizerKind,
    /// Per-entry initial weight (`init_total / num_views`).
    pub init_entry: f32,
    /// Minimum moves observed in stage `s` before promoting it from `s - 1`.
    pub promote_after: u64,
    stages: Vec<StageData>,
    /// Highest stage index currently promoted (allows O(1) fallback during eval).
    max_promoted: usize,
}

#[derive(Serialize, Deserialize)]
struct CheckpointHeader {
    layout: LayoutKind,
    stages_scheme: StageScheme,
    optimizer: OptimizerKind,
    init_entry: f32,
    max_promoted: usize,
    promoted_flags: Vec<bool>,
    stage_updates: Vec<u64>,
}

impl NTupleModel {
    pub fn new(
        layout: LayoutKind,
        stages_scheme: StageScheme,
        optimizer: OptimizerKind,
        init_total: f32,
        promote_after: u64,
    ) -> Self {
        let num_stages = stages_scheme.num_stages();
        let init_entry = init_total / (layout.num_views() as f32);
        let needs_tc = !matches!(optimizer, OptimizerKind::Fixed { .. });
        let entries = layout.total_entries();

        let mut stages = Vec::with_capacity(num_stages);
        for s in 0..num_stages {
            if s == 0 {
                stages.push(StageData {
                    w: vec![init_entry; entries],
                    tc: if needs_tc {
                        vec![[0.0; 2]; entries]
                    } else {
                        Vec::new()
                    },
                    promoted: true,
                    updates: 0,
                    pending_visits: 0,
                });
            } else {
                // Lazily allocated upon mature Weight Promotion.
                stages.push(StageData {
                    w: Vec::new(),
                    tc: Vec::new(),
                    promoted: false,
                    updates: 0,
                    pending_visits: 0,
                });
            }
        }

        Self {
            layout,
            stages_scheme,
            optimizer,
            init_entry,
            promote_after,
            stages,
            max_promoted: 0,
        }
    }

    pub fn stage_updates(&self) -> Vec<u64> {
        self.stages.iter().map(|s| s.updates).collect()
    }

    pub fn max_promoted_stage(&self) -> usize {
        self.max_promoted
    }

    #[inline(always)]
    fn extract_yeh4(board: Board) -> [u32; 32] {
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        {
            extract_neon::<32, 8>(board, &YEH4_HI, &YEH4_LO)
        }
        #[cfg(not(all(target_arch = "aarch64", target_endian = "little")))]
        {
            extract_scalar::<32>(board.ranks(), &YEH4_MAP)
        }
    }

    #[inline(always)]
    fn extract_mat8(board: Board) -> [u32; 64] {
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        {
            extract_neon::<64, 16>(board, &MAT8_HI, &MAT8_LO)
        }
        #[cfg(not(all(target_arch = "aarch64", target_endian = "little")))]
        {
            extract_scalar::<64>(board.ranks(), &MATSUZAKI8_MAP)
        }
    }

    /// Evaluates an afterstate using the appropriate (or highest promoted) stage.
    #[inline(always)]
    pub fn evaluate_board(&self, board: Board) -> f32 {
        let mut s = self.stages_scheme.stage_of(board);
        if s > self.max_promoted {
            s = self.max_promoted;
        }
        let w = &self.stages[s].w;
        match self.layout {
            LayoutKind::Yeh4 => {
                let ids = Self::extract_yeh4(board);
                let mut sum = 0.0f32;
                for &id in &ids {
                    // SAFETY: id < 4 * 16^6 == w.len()
                    sum += unsafe { *w.get_unchecked(id as usize) };
                }
                sum
            }
            LayoutKind::Matsuzaki8 => {
                let ids = Self::extract_mat8(board);
                let mut sum = 0.0f32;
                for &id in &ids {
                    // SAFETY: id < 8 * 16^6 == w.len()
                    sum += unsafe { *w.get_unchecked(id as usize) };
                }
                sum
            }
        }
    }

    /// Promotes uninitialized stages up to `target_stage` via Weight Promotion from `s - 1`.
    fn ensure_promoted(&mut self, target_stage: usize) {
        if target_stage <= self.max_promoted {
            return;
        }
        let needs_tc = !matches!(self.optimizer, OptimizerKind::Fixed { .. });
        let entries = self.layout.total_entries();
        for s in (self.max_promoted + 1)..=target_stage {
            let parent_w = self.stages[s - 1].w.clone();
            self.stages[s].w = parent_w;
            if needs_tc {
                self.stages[s].tc = vec![[0.0; 2]; entries];
            }
            self.stages[s].promoted = true;
            self.max_promoted = s;
        }
    }

    /// Performs a single TD update of `afterstate` toward `target`, returning the pre-update TD error.
    #[inline]
    pub fn update(&mut self, afterstate: Board, target: f32) -> f32 {
        let mut s = self.stages_scheme.stage_of(afterstate);
        if s > self.max_promoted {
            let next_s = self.max_promoted + 1;
            self.stages[next_s].pending_visits += 1;
            if self.stages[next_s].pending_visits >= self.promote_after {
                self.ensure_promoted(next_s);
                println!(
                    ">>> Promoted stage {} from stage {} (after {} visits, parent updates={})",
                    next_s,
                    next_s - 1,
                    self.stages[next_s].pending_visits,
                    self.stages[next_s - 1].updates
                );
            }
            s = s.min(self.max_promoted);
        }
        match self.layout {
            LayoutKind::Yeh4 => {
                let ids = Self::extract_yeh4(afterstate);
                self.update_indices(s, &ids, target)
            }
            LayoutKind::Matsuzaki8 => {
                let ids = Self::extract_mat8(afterstate);
                self.update_indices(s, &ids, target)
            }
        }
    }

    #[inline(always)]
    fn update_indices(&mut self, stage_idx: usize, ids: &[u32], target: f32) -> f32 {
        let stage = &mut self.stages[stage_idx];
        let w = &mut stage.w;
        let mut pred = 0.0f32;
        for &id in ids {
            pred += unsafe { *w.get_unchecked(id as usize) };
        }
        let err = target - pred;
        let inv_n = 1.0f32 / (ids.len() as f32);

        match self.optimizer {
            OptimizerKind::Fixed { lr } => {
                let delta = lr * inv_n * err;
                for &id in ids {
                    unsafe {
                        *w.get_unchecked_mut(id as usize) += delta;
                    }
                }
            }
            OptimizerKind::Tc { beta } => {
                let step = beta * inv_n * err;
                let abs_err = err.abs();
                let tc = &mut stage.tc;
                for &id in ids {
                    let idx = id as usize;
                    unsafe {
                        let [e, a] = *tc.get_unchecked(idx);
                        let alpha = if a == 0.0 { 1.0 } else { e.abs() / a };
                        *w.get_unchecked_mut(idx) += step * alpha;
                        *tc.get_unchecked_mut(idx) = [e + err, a + abs_err];
                    }
                }
            }
            OptimizerKind::DecayedTc { beta, decay } => {
                let step = beta * inv_n * err;
                let abs_err = err.abs();
                let tc = &mut stage.tc;
                for &id in ids {
                    let idx = id as usize;
                    unsafe {
                        let [e, a] = *tc.get_unchecked(idx);
                        let alpha = if a == 0.0 { 1.0 } else { e.abs() / a };
                        *w.get_unchecked_mut(idx) += step * alpha;
                        *tc.get_unchecked_mut(idx) = [decay * e + err, decay * a + abs_err];
                    }
                }
            }
        }
        stage.updates += 1;
        err
    }

    /// Saves sparse weights (non-default entries) for fast evaluation & compact storage.
    pub fn save_weights(&self, path: &Path) -> std::io::Result<()> {
        let tmp = path.with_extension("tmp");
        let file = File::create(&tmp)?;
        let mut w = BufWriter::with_capacity(1 << 20, file);
        let header = CheckpointHeader {
            layout: self.layout,
            stages_scheme: self.stages_scheme,
            optimizer: self.optimizer,
            init_entry: self.init_entry,
            max_promoted: self.max_promoted,
            promoted_flags: self.stages.iter().map(|s| s.promoted).collect(),
            stage_updates: self.stages.iter().map(|s| s.updates).collect(),
        };
        bincode::serialize_into(&mut w, &header)
            .map_err(|e| std::io::Error::other(e.to_string()))?;

        let init = self.init_entry;
        for stage in &self.stages {
            if !stage.promoted {
                continue;
            }
            let count = stage.w.iter().filter(|&&v| v != init).count() as u64;
            bincode::serialize_into(&mut w, &count)
                .map_err(|e| std::io::Error::other(e.to_string()))?;
            for (i, &v) in stage.w.iter().enumerate() {
                if v != init {
                    bincode::serialize_into(&mut w, &(i as u32, v))
                        .map_err(|e| std::io::Error::other(e.to_string()))?;
                }
            }
        }
        w.flush()?;
        std::fs::rename(tmp, path)?;
        Ok(())
    }

    /// Loads weights from a sparse checkpoint file (TC accumulators start fresh if training resumes).
    pub fn load_weights(path: &Path, alloc_tc: bool) -> std::io::Result<Self> {
        let file = File::open(path)?;
        let mut r = BufReader::with_capacity(1 << 20, file);
        let header: CheckpointHeader = bincode::deserialize_from(&mut r)
            .map_err(|e| std::io::Error::other(e.to_string()))?;
        let entries = header.layout.total_entries();
        let needs_tc = alloc_tc && !matches!(header.optimizer, OptimizerKind::Fixed { .. });

        let mut stages = Vec::with_capacity(header.promoted_flags.len());
        for (idx, &promoted) in header.promoted_flags.iter().enumerate() {
            if promoted {
                let mut weights = vec![header.init_entry; entries];
                let count: u64 = bincode::deserialize_from(&mut r)
                    .map_err(|e| std::io::Error::other(e.to_string()))?;
                for _ in 0..count {
                    let (k, v): (u32, f32) = bincode::deserialize_from(&mut r)
                        .map_err(|e| std::io::Error::other(e.to_string()))?;
                    weights[k as usize] = v;
                }
                stages.push(StageData {
                    w: weights,
                    tc: if needs_tc {
                        vec![[0.0; 2]; entries]
                    } else {
                        Vec::new()
                    },
                    promoted: true,
                    updates: header.stage_updates[idx],
                    pending_visits: 0,
                });
            } else {
                stages.push(StageData {
                    w: Vec::new(),
                    tc: Vec::new(),
                    promoted: false,
                    updates: 0,
                    pending_visits: 0,
                });
            }
        }

        Ok(Self {
            layout: header.layout,
            stages_scheme: header.stages_scheme,
            optimizer: header.optimizer,
            init_entry: header.init_entry,
            promote_after: 1_000_000,
            stages,
            max_promoted: header.max_promoted,
        })
    }
}

impl AfterstateEvaluator for NTupleModel {
    #[inline(always)]
    fn evaluate(&self, afterstate: Board) -> f32 {
        self.evaluate_board(afterstate)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{Rng, SeedableRng, rngs::StdRng};

    #[test]
    fn neon_and_scalar_pattern_indices_match_exactly() {
        let mut rng = StdRng::seed_from_u64(4242);
        for _ in 0..10_000 {
            let mut ranks = [0u8; 16];
            for r in &mut ranks {
                *r = rng.gen_range(0..=15);
            }
            let b = Board::from_ranks(ranks);
            assert_eq!(
                NTupleModel::extract_yeh4(b),
                extract_scalar::<32>(ranks, &YEH4_MAP)
            );
            assert_eq!(
                NTupleModel::extract_mat8(b),
                extract_scalar::<64>(ranks, &MATSUZAKI8_MAP)
            );
        }
    }

    #[test]
    fn tc_shrinks_step_on_oscillating_errors_and_stays_full_on_consistent_errors() {
        let mut model = NTupleModel::new(
            LayoutKind::Yeh4,
            StageScheme::Single,
            OptimizerKind::Tc { beta: 0.5 },
            0.0,
            0,
        );
        let b_osc = Board::from_ranks([1, 2, 1, 2, 2, 1, 2, 1, 1, 2, 1, 2, 2, 1, 2, 1]);
        let b_dir = Board::from_ranks([5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 4, 3, 6, 7, 8]);

        // Oscillating targets around 0 -> coherence drops toward 0.
        for i in 0..40 {
            let target = if i % 2 == 0 { 100.0 } else { -100.0 };
            model.update(b_osc, target);
        }
        let ids_osc = NTupleModel::extract_yeh4(b_osc);
        let [e_osc, a_osc] = model.stages[0].tc[ids_osc[0] as usize];
        assert!(
            e_osc.abs() / a_osc < 0.15,
            "expected low coherence, got {}",
            e_osc.abs() / a_osc
        );

        // Consistent positive targets -> coherence stays 1.0.
        for _ in 0..5 {
            model.update(b_dir, 10_000.0);
        }
        let ids_dir = NTupleModel::extract_yeh4(b_dir);
        let [e_dir, a_dir] = model.stages[0].tc[ids_dir[0] as usize];
        assert!(
            (e_dir.abs() / a_dir - 1.0).abs() < 1e-5,
            "expected coherence 1.0, got {}",
            e_dir.abs() / a_dir
        );
    }
}

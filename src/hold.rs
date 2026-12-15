//! Merge holds: a lattice-surgery merge that a radiation burst reaches is held
//! open until the burst decays.
//!
//! Bursts start on patches at random, with the same probability `rate` on
//! every patch in every lcycle. A burst reaches the patch it starts on and, with
//! a radius r > 0, every patch whose centre lies within r grid units of it (one
//! unit per tile), so one burst can hold several products at once.
//!
//! A product that a burst reaches during one of its lcycles is paused for `len`
//! lcycles: its patches stay reserved, its remaining lcycles wait, and its
//! children are unlocked `len` lcycles late. A burst that reaches a product
//! already held restarts its hold. Bursts on idle patches do not change the
//! schedule, and the errors they cause in idle memory are not modelled.
//!
//! Onsets come from their own random stream, so until the first burst lands
//! the schedule is the one PureMagic produces without holds.

use std::collections::HashMap;

use indexmap::IndexMap;
use rand::Rng;
use rand::SeedableRng;
use rand::rngs::StdRng;

/// A product held open by a burst.
pub(crate) struct HeldMerge {
    /// The patches the product keeps reserved while held.
    pub(crate) nodes: Vec<u16>,
    /// The last lcycle of the hold.
    pub(crate) until: usize,
    /// The lcycle in which the burst that started this hold reached the product.
    pub(crate) start: usize,
    /// Set when the product finished in the lcycle the burst reached it, so its
    /// children are unlocked when the hold ends.
    pub(crate) unlock: bool,
}

/// Counts reported at the end of a run.
#[derive(Default)]
pub(crate) struct HoldStats {
    /// Bursts started anywhere.
    pub(crate) bursts: usize,
    /// Bursts that reached a patch in use (scheduled or already held).
    pub(crate) bursts_on_busy: usize,
    /// Holds started; a product held twice counts twice.
    pub(crate) merges_held: usize,
    /// Holds restarted by a later burst.
    pub(crate) restarts: usize,
}

/// Burst onsets and the products they hold.
pub(crate) struct HoldModel {
    /// Burst onsets per patch per lcycle.
    pub(crate) rate: f64,
    /// Lcycles a product is held after a burst reaches it.
    pub(crate) len: usize,
    rng: StdRng,
    /// Position of the next onset in the stream of (lcycle, patch) slots,
    /// counted from lcycle 1, patch 0.
    next: u64,
    pub(crate) held: IndexMap<i32, HeldMerge>,
    pub(crate) stats: HoldStats,
    /// For each patch, the patches a burst starting there reaches; empty when
    /// a burst reaches only its own patch.
    pub(crate) reach: Vec<Vec<u16>>,
    /// Burst radius in grid units (0: one patch).
    pub(crate) radius: f64,
    /// Each product's holds, as (lcycle hit, lcycles held).
    pub(crate) held_log: HashMap<i32, Vec<(usize, usize)>>,
}

impl HoldModel {
    /// A model with bursts of one patch; see [`HoldModel::set_radius`].
    ///
    /// # Panics
    ///
    /// If `rate` is not strictly between 0 and 1.
    pub(crate) fn new(rate: f64, len: usize, seed: u64) -> Self {
        assert!(rate > 0.0 && rate < 1.0, "hold rate must be in (0, 1)");
        let mut m = HoldModel {
            rate,
            len,
            rng: StdRng::seed_from_u64(seed),
            next: 0,
            held: IndexMap::new(),
            stats: HoldStats::default(),
            reach: Vec::new(),
            radius: 0.0,
            held_log: HashMap::new(),
        };
        m.next = m.gap();
        m
    }

    /// Makes every burst reach the patches within `radius` grid units of where
    /// it starts; `pos` holds each patch's position, indexed by node id.
    pub(crate) fn set_radius(&mut self, radius: f64, pos: &[(f32, f32)]) {
        self.radius = radius;
        if radius <= 0.0 {
            self.reach.clear();
            return;
        }
        let r2 = radius * radius + 1e-9;
        self.reach = pos
            .iter()
            .map(|&(x0, y0)| {
                (0..pos.len())
                    .filter(|&j| {
                        let (dx, dy) = (pos[j].0 as f64 - x0 as f64, pos[j].1 as f64 - y0 as f64);
                        dx * dx + dy * dy <= r2
                    })
                    .map(|j| j as u16)
                    .collect()
            })
            .collect();
    }

    /// Mean number of patches one burst reaches.
    pub(crate) fn mean_reach(&self) -> f64 {
        if self.reach.is_empty() {
            return 1.0;
        }
        self.reach.iter().map(|r| r.len()).sum::<usize>() as f64 / self.reach.len() as f64
    }

    /// Marks in `hit` the patches that a burst starting on `centre` reaches.
    pub(crate) fn mark(&self, centre: u16, hit: &mut [bool]) {
        match self.reach.get(centre as usize) {
            Some(r) => r.iter().for_each(|&n| hit[n as usize] = true),
            None => hit[centre as usize] = true,
        }
    }

    /// Slots skipped before the next onset, geometric with success probability `rate`.
    fn gap(&mut self) -> u64 {
        let u: f64 = self.rng.r#gen::<f64>();
        ((1.0 - u).ln() / (1.0 - self.rate).ln()).floor() as u64
    }

    /// Writes into `out` the patches that bursts start on in `lcycle` (counted
    /// from 1). Onsets in lcycles skipped since the last call are dropped, so the
    /// caller must call this every lcycle.
    pub(crate) fn onsets(&mut self, lcycle: usize, n_nodes: usize, out: &mut Vec<u16>) {
        out.clear();
        let start = (lcycle as u64 - 1) * n_nodes as u64;
        let end = start + n_nodes as u64;
        while self.next < end {
            if self.next >= start {
                out.push((self.next - start) as u16);
                self.stats.bursts += 1;
            }
            self.next += 1 + self.gap();
        }
    }

    /// The patches reserved by products whose hold has not ended.
    pub(crate) fn held_nodes(&self) -> impl Iterator<Item = u16> + '_ {
        self.held.values().flat_map(|h| h.nodes.iter().copied())
    }

    /// Whether product `pp_id` is held open.
    pub(crate) fn is_held(&self, pp_id: i32) -> bool {
        self.held.contains_key(&pp_id)
    }

    /// Ends the holds whose last lcycle is `lcycle` and returns the products
    /// whose children are now unlocked.
    pub(crate) fn release(&mut self, lcycle: usize) -> Vec<i32> {
        let mut unlocked = Vec::new();
        let log = &mut self.held_log;
        self.held.retain(|&id, h| {
            if h.until <= lcycle {
                log.entry(id).or_default().push((h.start, h.until - h.start));
                if h.unlock {
                    unlocked.push(id);
                }
                false
            } else {
                true
            }
        });
        unlocked
    }
}

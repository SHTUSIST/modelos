// SPDX-License-Identifier: MIT
//! Strata's draft choice for a verify window, ported from its source
//! (`src/spec/draft_policy.cpp`, `src/spec/suffix_drafter.cpp`, Strata
//! 0.1.45.3): prompt lookup proposes the tokens that followed an earlier
//! repeat of the context, and the draft policy takes that window instead of
//! the MTP's only when its expected tokens per millisecond, learned online
//! from accepted drafts and measured round times, beat the MTP window's by
//! the margin. Verification decides every token either way, so the choice
//! changes speed, never the answer (`docs/algorithms.md` F6).

/// The widest verify window (Strata's `DraftPolicy::kMaxT`, `kVerifyMaxT`).
pub const MAX_T: usize = 8;
const BUCKETS: usize = 4;
/// A round's cost by window size relative to one token, for sizes not yet
/// measured (the measured round times replace it).
const SHAPE: [f64; MAX_T + 1] = [0.0, 1.0, 1.35, 1.7, 2.05, 2.45, 2.85, 3.25, 3.6];
const COST_ALPHA: f64 = 0.1;
const TOK_ALPHA: f64 = 0.05;
const DECAY: f64 = 0.97;
/// Before a bucket has data: the longer the match, the likelier its
/// continuation, worth four observations.
const PRIOR_Q: [f64; BUCKETS] = [0.75, 0.88, 0.93, 0.96];
const PRIOR_N: f64 = 4.0;
/// A lookup window size is tried this often before its guessed cost can veto it.
const PROBES: f64 = 3.0;
/// A size not measured for this many rounds is tried again for a confident lookup.
const STALE_ROUNDS: f64 = 300.0;
const MARGIN: f64 = 0.03;
/// Strata's serve defaults: `--suffix-draft 3` (the drafter's floor is 3),
/// a match extended back up to 64 tokens, the 4 most recent ends of a trigram.
pub const MIN_MATCH: usize = 3;
pub const MAX_MATCH: usize = 64;
const WAYS: usize = 4;

/// Learned statistics stay in DraftPolicy. Each hook takes one settings
/// snapshot, so a policy change does not replace observations with defaults.
#[derive(Clone, Copy)]
pub struct Options {
    pub cost_alpha: f64,
    pub token_alpha: f64,
    pub decay: f64,
    pub margin: f64,
    pub confidence: f64,
    pub probes: f64,
    pub stale: f64,
    pub prior: f64,
    pub width: usize,
}
impl Default for Options {
    fn default() -> Self {
        Self {
            cost_alpha: COST_ALPHA, token_alpha: TOK_ALPHA, decay: DECAY, margin: MARGIN,
            confidence: 0.85, probes: PROBES, stale: STALE_ROUNDS, prior: PRIOR_N, width: MAX_T,
        }
    }
}

/// A round's window: its size (1 + drafts) and whether its drafts are the
/// lookup's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pick {
    pub lookup: bool,
    pub t: usize,
}

/// Strata's `DraftPolicy`, one per Instance (Strata keeps one per serve
/// process).
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct DraftPolicy {
    max_t: usize,
    cost: [f64; MAX_T + 1],
    cost_n: [f64; MAX_T + 1],
    mtp_tok: [f64; MAX_T + 1],
    mtp_n: [f64; MAX_T + 1],
    ok: [f64; BUCKETS],
    bad: [f64; BUCKETS],
    rounds: f64,
    last: [f64; MAX_T + 1],
}

fn bucket(matched: usize) -> usize {
    if matched < 6 {
        0
    } else if matched < 12 {
        1
    } else if matched < 24 {
        2
    } else {
        3
    }
}

impl DraftPolicy {
    pub const fn new(max_t: usize) -> Self {
        let max_t = if max_t < 1 {
            1
        } else if max_t > MAX_T {
            MAX_T
        } else {
            max_t
        };
        Self {
            max_t,
            cost: [0.0; MAX_T + 1],
            cost_n: [0.0; MAX_T + 1],
            mtp_tok: [0.0; MAX_T + 1],
            mtp_n: [0.0; MAX_T + 1],
            ok: [0.0; BUCKETS],
            bad: [0.0; BUCKETS],
            rounds: 0.0,
            last: [0.0; MAX_T + 1],
        }
    }
    /// The acceptance rate of lookup drafts whose match was about this long.
    pub fn lookup_rate(&self, matched: usize) -> f64 {
        self.lookup_with(matched, PRIOR_N)
    }
    fn lookup_with(&self, matched: usize, prior: f64) -> f64 {
        let b = bucket(matched);
        (self.ok[b] + prior * PRIOR_Q[b]) / (self.ok[b] + self.bad[b] + prior)
    }
    /// The measured round time of a window of `t` tokens, or one scaled
    /// from the measured sizes, each weighted by how often it was seen.
    pub fn cost_ms(&self, t: usize) -> f64 {
        let t = t.clamp(1, MAX_T);
        if self.cost_n[t] > 0.0 {
            return self.cost[t];
        }
        let (mut num, mut den) = (0.0, 0.0);
        for u in 1..=MAX_T {
            if self.cost_n[u] > 0.0 {
                let w = self.cost_n[u].min(20.0);
                num += w * self.cost[u] * SHAPE[t] / SHAPE[u];
                den += w;
            }
        }
        if den > 0.0 {
            num / den
        } else {
            SHAPE[t]
        }
    }
    fn stale(&self, t: usize, horizon: f64) -> bool {
        self.cost_n[t] > 0.0 && self.rounds - self.last[t] > horizon
    }
    fn mtp_tokens(&self, t: usize) -> f64 {
        if self.mtp_n[t] > 0.0 {
            self.mtp_tok[t]
        } else {
            1.0 + 0.7 * (t as f64 - 1.0)
        }
    }
    /// Select and write back the MTP window; `lookup_k` is the proposal length
    /// (0: none), `matched` its match length, `agrees` its first-token agreement.
    pub fn choose(&self, t_mtp: &mut usize, lookup_k: usize, matched: usize, agrees: bool) -> Pick {
        self.choose_with(&Options::default(), t_mtp, lookup_k, matched, agrees)
    }
    /// Apply the active tuning snapshot to the next proposal.
    pub fn choose_with(&self, options: &Options, t_mtp: &mut usize, lookup_k: usize, matched: usize, agrees: bool) -> Pick {
        let width = self.max_t.min(options.width.max(1));
        let mut pick = Pick {
            lookup: false,
            t: (*t_mtp).clamp(1, width),
        };
        for t in 1..pick.t {
            if self.mtp_tokens(t) / self.cost_ms(t) > self.mtp_tokens(pick.t) / self.cost_ms(pick.t) {
                pick.t = t;
            }
        }
        *t_mtp = pick.t;
        if lookup_k == 0 || (pick.t > 1 && !agrees) {
            return pick;
        }
        let base = self.mtp_tokens(pick.t) / self.cost_ms(pick.t);
        let q = self.lookup_with(matched, options.prior);
        let (mut e, mut qi, mut best) = (1.0, 1.0, 0.0);
        let mut best_t = 0;
        let widest = lookup_k.min(width - 1);
        for k in 1..=widest {
            qi *= q;
            e += qi;
            let r = e / self.cost_ms(k + 1);
            if r > best {
                best = r;
                best_t = k + 1;
            }
        }
        let t_full = widest + 1;
        if best_t > 0 && best > base * (1.0 + options.margin) {
            pick.lookup = true;
            pick.t = best_t;
            // A wider size whose cost has gone stale is measured again, so
            // one slow stretch cannot price it out for good.
            if best_t < t_full && q >= options.confidence && self.stale(t_full, options.stale) {
                pick.t = t_full;
            }
            return pick;
        }
        // A guessed cost can keep a size from ever being measured: the first
        // few times a confident lookup needs one not measured yet, it is tried.
        if t_full > pick.t && (self.cost_n[t_full] < options.probes || self.stale(t_full, options.stale)) && q >= options.confidence {
            pick.lookup = true;
            pick.t = t_full;
        }
        pick
    }
    /// After the round: the window it used, the drafts accepted, the match
    /// length, and the round's time (verify, commit and draft).
    pub fn observe(
        &mut self,
        lookup: bool,
        t: usize,
        accepted: usize,
        matched: usize,
        round_ms: f64,
    ) {
        self.observe_with(&Options::default(), lookup, t, accepted, matched, round_ms);
    }

    /// Retain the observations, weighting new samples by the current settings.
    pub fn observe_with(
        &mut self, options: &Options, lookup: bool, t: usize,
        accepted: usize, matched: usize, round_ms: f64,
    ) {
        let t = t.clamp(1, MAX_T);
        if round_ms > 0.0 {
            self.cost[t] = if self.cost_n[t] > 0.0 {
                (1.0 - options.cost_alpha) * self.cost[t] + options.cost_alpha * round_ms
            } else {
                round_ms
            };
            self.cost_n[t] += 1.0;
            self.last[t] = self.rounds;
        }
        self.rounds += 1.0;
        if lookup {
            let b = bucket(matched);
            self.ok[b] = options.decay * self.ok[b] + accepted as f64;
            self.bad[b] = options.decay * self.bad[b] + if accepted + 1 < t { 1.0 } else { 0.0 };
        } else {
            let got = accepted as f64 + 1.0;
            self.mtp_tok[t] = if self.mtp_n[t] > 0.0 {
                (1.0 - options.token_alpha) * self.mtp_tok[t] + options.token_alpha * got
            } else {
                got
            };
            self.mtp_n[t] += 1.0;
        }
    }
}

/// Strata's `SuffixDrafter::propose` over a Request's history (its prompt,
/// then its accepted output; the last token is the one the window feeds):
/// the earlier ends of the current trigram, most recent first, each match
/// extended backwards up to `max_match`, the longest kept (the most recent
/// on a tie). Strata's index holds a trigram's `WAYS` most recent ends, the
/// current one among them, so `WAYS - 1` earlier ends are candidates.
/// Writes up to `max_k` of the tokens that followed the best match and
/// returns how many, and the match's length; nothing below `min_match`.
pub fn propose_with(
    history: &[u32],
    max_k: usize,
    min_match: usize,
    max_match: usize,
    out: &mut [u32],
) -> (usize, usize) {
    let n = history.len();
    if n < 4 || max_k == 0 {
        return (0, 0);
    }
    let cur = n - 1;
    let key = [history[cur - 2], history[cur - 1], history[cur]];
    let (mut best_end, mut best_len, mut ways) = (0usize, 0usize, 0usize);
    let mut p = cur;
    while p > 2 && ways < WAYS - 1 {
        p -= 1;
        if history[p - 2..=p] != key {
            continue;
        }
        ways += 1;
        let mut len = 0;
        while len < max_match && len <= p && history[p - len] == history[cur - len] {
            len += 1;
        }
        if len > best_len {
            best_len = len;
            best_end = p;
        }
    }
    if best_len < min_match.max(3) {
        return (0, 0);
    }
    // The continuation may run into the current suffix (periodic text).
    let mut k = 0;
    for &token in &history[best_end + 1..=cur] {
        if k == max_k || k == out.len() {
            break;
        }
        out[k] = token;
        k += 1;
    }
    (k, best_len)
}

#[cfg(test)]
mod tests {
    //! Strata's own cases (`src/spec/draft_policy_test.cpp`,
    //! `src/spec/suffix_drafter_test.cpp`), the opt-in `--lookup-chain`
    //! ones aside.
    use super::*;

    fn cost(t: usize) -> f64 {
        19.0 + 10.5 * (t as f64 - 1.0)
    }

    #[test]
    fn no_proposal_keeps_the_mtp_window() {
        let mut p = DraftPolicy::new(6);
        for _ in 0..50 {
            p.observe(false, 4, 2, 0, cost(4));
        }
        let mut mtp = 4;
        assert_eq!(p.choose(&mut mtp, 0, 0, true), Pick { lookup: false, t: 4 });
        assert_eq!(mtp, 4);
        assert_eq!(p.choose(&mut 4, 5, 30, false), Pick { lookup: false, t: 4 });
        assert!(p.choose(&mut 1, 5, 30, false).lookup);
    }

    #[test]
    fn buckets_learn_rejected_and_accepted_matches_apart() {
        let mut p = DraftPolicy::new(6);
        for _ in 0..50 {
            p.observe(false, 4, 2, 0, cost(4));
        }
        for t in 2..=6 {
            p.observe(false, t, 0, 0, cost(t));
        }
        for _ in 0..40 {
            p.observe(true, 6, 0, 4, cost(6));
        }
        assert!(p.lookup_rate(4) < 0.15);
        assert!(!p.choose(&mut 4, 5, 4, true).lookup);
        for _ in 0..40 {
            p.observe(true, 6, 5, 30, cost(6));
        }
        assert!(p.lookup_rate(30) > 0.9);
        assert_eq!(p.choose(&mut 4, 5, 30, true), Pick { lookup: true, t: 6 });
        assert!(!p.choose(&mut 4, 5, 4, true).lookup, "short matches still not taken");
        assert!(p.choose(&mut 4, 20, 30, true).t <= 6, "never beyond the cap");
    }

    #[test]
    fn a_mediocre_lookup_does_not_replace_a_strong_mtp() {
        let mut p = DraftPolicy::new(8);
        for _ in 0..50 {
            p.observe(false, 3, 2, 0, cost(3));
        }
        for t in 2..=8 {
            p.observe(false, t, t - 1, 0, cost(t));
        }
        for _ in 0..40 {
            p.observe(true, 4, 2, 8, cost(4));
        }
        assert!(!p.choose(&mut 3, 7, 8, true).lookup);
    }

    #[test]
    fn an_unmeasured_size_is_probed_then_priced() {
        let mut p = DraftPolicy::new(6);
        for _ in 0..50 {
            p.observe(false, 4, 3, 0, cost(4));
        }
        assert_eq!(p.choose(&mut 4, 5, 40, true), Pick { lookup: true, t: 6 });
        for _ in 0..3 {
            p.observe(true, 6, 5, 40, 3.0 * cost(6));
        }
        assert!(!p.choose(&mut 4, 5, 40, true).lookup);
    }

    #[test]
    fn a_stale_wide_size_is_tried_again() {
        let mut p = DraftPolicy::new(6);
        for _ in 0..50 {
            p.observe(false, 4, 3, 0, cost(4));
        }
        for t in 2..=6 {
            for _ in 0..4 {
                p.observe(false, t, t - 1, 0, cost(t));
            }
        }
        for _ in 0..6 {
            p.observe(true, 6, 5, 40, 4.0 * cost(6));
        }
        for _ in 0..30 {
            p.observe(true, 4, 3, 40, cost(4));
        }
        let mut saw6 = false;
        for _ in 0..400 {
            let k = p.choose(&mut 4, 5, 40, true);
            if k.lookup && k.t == 6 {
                saw6 = true;
                p.observe(true, 6, 5, 40, cost(6));
                break;
            }
            p.observe(k.lookup, k.t, k.t - 1, 40, cost(k.t));
        }
        assert!(saw6);
    }

    #[test]
    fn a_repeat_proposes_its_continuation() {
        let doc = [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 10, 11, 12];
        let mut out = [0u32; 8];
        let (n, matched) = propose_with(&doc, 5, 3, 32, &mut out);
        assert_eq!((n, out[0], out[4], matched), (5, 13, 17, 3));
    }

    #[test]
    fn no_earlier_occurrence_proposes_nothing() {
        let mut out = [0u32; 4];
        assert_eq!(
            propose_with(&[1, 2, 3, 4, 5, 6, 7], 4, 3, 32, &mut out).0,
            0
        );
    }

    #[test]
    fn the_longest_match_wins_over_the_most_recent() {
        let doc = [
            7, 8, 1, 2, 3, 100, 101, 9, 1, 2, 3, 200, 201, 50, 7, 8, 1, 2, 3,
        ];
        let mut out = [0u32; 2];
        assert_eq!(propose_with(&doc, 2, 3, 32, &mut out), (2, 5));
        assert_eq!(out, [100, 101]);
    }

    #[test]
    fn a_match_below_min_match_is_ignored() {
        let mut out = [0u32; 2];
        assert_eq!(
            propose_with(&[1, 2, 3, 9, 5, 2, 3], 2, 4, 32, &mut out).0,
            0
        );
    }

    #[test]
    fn periodic_text_continues_into_the_current_suffix() {
        let mut out = [0u32; 6];
        let (n, _) = propose_with(&[1, 2, 3, 1, 2, 3, 1, 2, 3], 6, 3, 32, &mut out);
        assert!(n >= 3 && out[..3] == [1, 2, 3]);
    }

    #[test]
    fn a_long_history_still_proposes() {
        let doc: [u32; 5000] = core::array::from_fn(|i| (i % 997) as u32);
        let mut out = [0u32; 4];
        assert!(propose_with(&doc, 4, 3, 32, &mut out).0 > 0);
    }
}

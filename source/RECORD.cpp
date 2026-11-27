// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Renan F. Franco da Silva, Thiago A. de Queiroz,
// Rafael C. S. Schouery
//
// This file is part of RECORD and is licensed under the MIT License.
// See the LICENSE file at the repository root for details.

#include <algorithm>
#include <cassert>
#include <climits>
#include <ctime>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <random>
#include <sstream>
#include <tuple>
#include <vector>

#define MAX_MEMORY INT_MAX
#define DIFF_MAX_CARD 1
#define DIFF_MIN_CARD 0
#define MIN_STATES_SR 2000

#ifndef FEATURE_DIVISIBILITY_BOUND
  #define FEATURE_DIVISIBILITY_BOUND 1
#endif
#ifndef FEATURE_HEURISTICS
  #define FEATURE_HEURISTICS 1
#endif
#ifndef FEATURE_HEURISTIC_TRY_TO_EXTEND
  #define FEATURE_HEURISTIC_TRY_TO_EXTEND FEATURE_HEURISTICS
#endif
#ifndef FEATURE_HEURISTIC_SAMPLE_LB
  #define FEATURE_HEURISTIC_SAMPLE_LB FEATURE_HEURISTICS
#endif
#ifndef FEATURE_HEURISTIC_SUBSET
  #define FEATURE_HEURISTIC_SUBSET FEATURE_HEURISTICS
#endif
#ifndef FEATURE_HEURISTIC_TWO_OPT
  #define FEATURE_HEURISTIC_TWO_OPT FEATURE_HEURISTICS
#endif
#ifndef FEATURE_COMPLETION_FEATURES
  #define FEATURE_COMPLETION_FEATURES 1
#endif
#ifndef FEATURE_ITEM_AGGREGATION
  #define FEATURE_ITEM_AGGREGATION 1
#endif
#ifndef FEATURE_MULTIPLICITY_REDUCTION
  #define FEATURE_MULTIPLICITY_REDUCTION 1
#endif
#ifndef FEATURE_FIX_BY_DOMINANCE
  #define FEATURE_FIX_BY_DOMINANCE 1
#endif
#ifndef FEATURE_SKIP_NEXTS
  #define FEATURE_SKIP_NEXTS 1
#endif
#ifndef FEATURE_SMART_EXPAND
  #define FEATURE_SMART_EXPAND 1
#endif

using namespace std;
using ll = long long;
using vi = vector<int>;
#define SZ(v) ((int)v.size ())
#define all(a) a.begin (), a.end ()
#define FOR(i, b) for (int i = 0; i < (b); i++)
#define REV(i, b) for (int i = (b) - 1; i >= 0; i--)
#define DET(a1, a2, b1, b2) ((a1) * (__int128_t)(b2) - (a2) * (__int128_t)(b1))
#define NEXT_R (next_r)
#define NEXT_L (next_l)
using pll = pair<ll, ll>;
using mask_data = unsigned long long;
const int SZMASK = (8 * sizeof (mask_data)), TIME_LIMIT = 1200;
const bool verbose = false;
using prod = __int128_t;
uint64_t rng = 88172645463325252ull;

struct timespec t0, t1;
double give_time () {
  clock_gettime (CLOCK_MONOTONIC, &t1);
  return (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) / 1e9;
}

inline int nextFreeBit (mask_data mask) {
  mask_data x = (~mask & (mask + 1));
  return x == 0 ? 0 : __builtin_ctzll (x);
}

struct Item {
  ll p, w;
  // Item IDs must be numbered from 0 to n - 1, in insertion order.
  int id, d, dr, val;

  Item (ll p_, ll w_, int id_, int d_) : p (p_), w (w_), id (id_), d (d_), dr (d_), val (0) {}

  Item () : p (-1), w (-1), id (-1), d (-1), dr (-1), val (-1) {}

  bool operator< (const Item &i2) const { return DET (p, w, i2.p, i2.w) != 0 ? DET (p, w, i2.p, i2.w) > 0 : w > i2.w; }
};

struct State {
  ll p, w;
  mask_data mask;
  State (ll p_, ll w_, mask_data mask_) : p (p_), w (w_), mask (mask_) {}
};

struct Range {
  int l, r;
};

struct Solver;

struct Candidate {
  ll bound, lambda;
  int id, k;
  vi sol;
  ll obj = -1;
  bool feasible = false;
  int valid = 1;
  bool done = false;
  bool started = false;
  ll W2 = 0;
  ll p_to_add = 0;
  shared_ptr<Solver> solver;

  Candidate (ll bound_, ll lambda_, int id_, int k_, vi sol_ = {})
      : bound (bound_), lambda (lambda_), id (id_), k (k_), sol (move (sol_)) {}

  bool operator< (const Candidate &cb) const { return bound > cb.bound; }
};

struct solver_feature_flags {
  bool divisibility_bound = FEATURE_DIVISIBILITY_BOUND;
  bool heuristic_try_to_extend = FEATURE_HEURISTIC_TRY_TO_EXTEND;
  bool heuristic_sample_lb = FEATURE_HEURISTIC_SAMPLE_LB;
  bool heuristic_subset = FEATURE_HEURISTIC_SUBSET;
  bool heuristic_two_opt = FEATURE_HEURISTIC_TWO_OPT;
  bool completion_features = FEATURE_COMPLETION_FEATURES;
  bool item_aggregation = FEATURE_ITEM_AGGREGATION;
  bool multiplicity_reduction = FEATURE_MULTIPLICITY_REDUCTION;
  bool fix_by_dominance = FEATURE_FIX_BY_DOMINANCE;
  bool skip_nexts = FEATURE_SKIP_NEXTS;
  bool smart_expand = FEATURE_SMART_EXPAND;
};

struct Solver {
  static constexpr int kSkipExpandStreakThreshold = 40;

  // Item containers (working, original copy, and sorted snapshot for reductions).
  vector<Item> items;
  vector<Item> original_items;
  vector<Item> sorted_items;

  // Core objective/weight trackers.
  ll W;
  ll p_inc;
  ll w_inc;
  ll ws;
  ll ps;
  ll max_bin;
  ll p_fix;
  ll w_fix;

  // Counters and adaptive thresholds.
  ll div_state_counter;
  ll div_sort_threshold;
  ll threshold_div_weak;
  ll cnt_sr;
  ll threshold_sr;
  ll cnt_heur;
  ll threshold_heur;
  ll cnt_dom;
  ll threshold_dom;
  ll threshold_can_gen;

  // Split positions and incumbent reconstruction limits.
  int b;
  int l;
  int r;
  int N;
  int cur_bit;
  int l_inc;
  int r_inc;
  int lu;
  int ru;
  int next_l;
  int next_r;
  int reduction_left_end = -1, reduction_right_begin = 0;

  mask_data mask_inc;

  // Current DP frontier.
  vector<State> states;
  vector<State> next_states;

  // Backtracking and reduction helpers.
  vi suff_gcd;
  vi its_last;
  vi its_inc;
  vi d_last;
  vi d_inc;
  vi dmiddle;

  bool extended, improved;

  ll last_inc;
  ll lb;
  ll feasible_sol_val;
  ll INF;

  vi feasible_sol;
  Item best_item = Item (0, 1, -1, 0);

  // Deferred sort partitions.
  vector<Range> left_ranges;
  vector<Range> right_ranges;

  // Run-state flags.
  bool is_surrogate_run, surrogate_is_opt, items_are_sorted, is_reduced, inc_was_reduced, reduction_skipped,
      div_bound_weak;

  // Recovery/expansion bookkeeping.
  int cnt_rec = 0;
  bool zero_on_first_iter = false;
  int zero_keep_first_iter_left = 0;
  int zero_keep_first_iter_right = 0;
  int skipped_by_can_gen = 0;
  ll cnt_d_expand = 0;

  // Incremental Solve() execution state.
  bool solve_run_initialized = false;
  bool solve_run_in_outer_loop = false;
  ll solve_run_cnt_d_limit = LLONG_MAX;
  ll solve_run_W_saved = 0;
  ll solve_run_fc_bound = -1;

  // Surrogate subproblem scheduling state.
  ll surrogate_budget = 20 * MIN_STATES_SR;
  ll surrogate_next_batch = 20 * MIN_STATES_SR;
  int surrogate_next_batch_div = 1;

  solver_feature_flags feature_flags;
  vector<Candidate> candidates;

  Solver (int n, bool is_surrogate_run_ = false, solver_feature_flags feature_flags_ = {})
      : its_last (SZMASK), its_inc (SZMASK), d_last (SZMASK), d_inc (SZMASK), last_inc (-1), lb (-1),
        feasible_sol_val (-1), is_surrogate_run (is_surrogate_run_), surrogate_is_opt (false), items_are_sorted (false),
        is_reduced (false), inc_was_reduced (false), reduction_skipped (false), feature_flags (feature_flags_) {
    items.reserve (n);
    original_items.reserve (n);
    states.reserve (n);
    next_states.reserve (n);
    left_ranges.reserve (2 * ceil (log2 (n)));
    right_ranges.reserve (2 * ceil (log2 (n)));
  }

  // Public API
  void add_item (ll p, ll w, int d = 1) {
    const int id = SZ (original_items);
    items.push_back (Item (p, w, id, d));
    original_items.push_back (Item (p, w, id, d));
    best_item = min (best_item, items.back ());
  }

  ll Solve (ll W_, ll p_to_add = 0, ll cnt_d_budget = -1, bool *paused = nullptr) {
    if (paused)
      *paused = false;

    if (!solve_run_initialized) {
      solve_run_initialized = true;
      W = W_;
      preprocess ();
      p_fix += p_to_add;
    }

    if (cnt_d_budget >= 0)
      solve_run_cnt_d_limit = cnt_d_expand + cnt_d_budget;

    while (!items.empty ()) {
      if (!solve_run_in_outer_loop) {
        solve_run_W_saved = W;
        if (preparation ()) {
          bool sucess = recover_solution ();
          assert (sucess);
          break;
        }
        // complete_sort ();
        // FOR(i, N - 1)
        //   assert (items[i].p * (prod)items[i + 1].w >= items[i + 1].p * (prod)items[i].w);

        solve_run_fc_bound = p_fix ? LLONG_MAX : -1;
        zero_keep_first_iter_left = 0;
        zero_keep_first_iter_right = 0;
        skipped_by_can_gen = 0;
        solve_run_in_outer_loop = true;
      }

      while (!states.empty () && (NEXT_L >= 0 || NEXT_R < N)) {
        if (!div_bound_weak && div_state_counter >= threshold_div_weak) {
          div_bound_weak = true;
          divisibility_bound_weak ();
        }

        if (div_state_counter >= div_sort_threshold) {
          complete_sort ();
          divisibility_bound ();
          div_sort_threshold *= 2;
          div_state_counter = 0;
        }

        if (feature_flags.heuristic_sample_lb)
          improve_lb_sample ();

        if (cnt_heur > threshold_heur) {
          improve_lb ();
          threshold_heur *= 2;
          cnt_heur = 0;
        }

        if ((cnt_sr > threshold_sr || SZ (states) > MIN_STATES_SR) && !is_surrogate_run && solve_run_fc_bound == -1) {
          solve_run_fc_bound = solve_linear_surrogate ();
          if (surrogate_is_opt)
            break;
        }
        if (run_integer_surrogate_step ())
          break;

        if (solve_run_fc_bound != -1 && solve_run_fc_bound <= p_inc)
          break;
        if (last_inc != -1 && p_inc + p_fix >= last_inc)
          break;

        if (cnt_d_expand >= solve_run_cnt_d_limit) {
          assert (paused);
          *paused = true;
          return -1;
        }

        if (items_are_sorted && !is_reduced && !reduction_skipped && candidates.empty ()) {
          is_reduced = true;
          apply_reduction ();
        }

        l = next_l = find_next_l (next_l);
        if (l >= 0) {
          next_l = find_next_l (l - 1);
          tight_demand (l, false);
          // cout << l << ' ' << items[l].id << ' ' << items[l].p << ' ' << items[l].w << '\n';
          // cout << next_l << ' ' << items[next_l].id << ' ' << items[next_l].p << ' ' << items[next_l].w << '\n';
          if (!smart_expand (l, false))
            return -1;
        }

        r = next_r = find_next_r (next_r);
        if (r < N) {
          next_r = find_next_r (r + 1);
          tight_demand (r, true);
          // cout << r << ' ' << items[r].id << ' ' << items[r].p << ' ' << items[r].w << '\n';
          // cout << next_r << ' ' << items[next_r].id << ' ' << items[next_r].p << ' ' << items[next_r].w << '\n';
          if (!smart_expand (r, true))
            return -1;
        }
      }
      W = solve_run_W_saved;
      if (p_inc == feasible_sol_val) {
        FOR (i, SZ (feasible_sol))
          original_items[i].val += feasible_sol[i];
        break;
      }
      if (surrogate_is_opt || recover_solution ())
        break;

      solve_run_in_outer_loop = false;
    }

    swap (items, original_items);
    ll sum_p = 0, sum_w = 0;
    for (auto &it : items) {
      sum_p += it.val * it.p;
      sum_w += it.val * it.w;
    }
    assert (sum_w <= W_ && sum_p == p_inc + p_fix);
    return p_inc + p_fix;
  }
  // Search loop helpers
  inline void bump_state_counters () {
    ll s = SZ (states);
    div_state_counter += s;
    cnt_sr += s;
    cnt_heur += s;
    cnt_dom += s;
  }

  inline void decrease_max_bin (ll delta) {
    if (feature_flags.completion_features)
      max_bin -= delta;
  }

  bool smart_expand (int i, bool right) {
    if (!feature_flags.smart_expand) {
      if (!expand (i, right))
        return false;
      return true;
    }

    int &zero_keep_first_iter = right ? zero_keep_first_iter_right : zero_keep_first_iter_left;
    bool run_expand = zero_keep_first_iter <= threshold_can_gen || skipped_by_can_gen >= kSkipExpandStreakThreshold;
    if (!run_expand) {
      ll probe_min_req = W;
      run_expand = can_generate_state (i, right, true, probe_min_req);
      if (run_expand) {
        threshold_can_gen *= 2;
        zero_keep_first_iter = 0;
      }
    }

    if (!run_expand) {
      zero_keep_first_iter++;
      skipped_by_can_gen++;
      bump_state_counters ();
      return true;
    }

    if (!expand (i, right))
      return false;

    skipped_by_can_gen = 0;
    zero_keep_first_iter = zero_on_first_iter ? zero_keep_first_iter + 1 : 0;
    return true;
  }

  // Preprocessing and reduction
  void complete_sort () {
    if (items_are_sorted)
      return;
    for (auto &rg : left_ranges) {
      if (rg.r - rg.l > 1)
        sort (items.begin () + rg.l, items.begin () + rg.r);
    }
    for (auto &rg : right_ranges) {
      if (rg.r - rg.l > 1)
        sort (items.begin () + rg.l, items.begin () + rg.r);
    }
    left_ranges.clear ();
    right_ranges.clear ();
    items_are_sorted = true;
  }

  inline void add_range (int L, int R, bool right) {
    if (R - L <= 1)
      return;

    if (R - L == 2) {
      Item &i1 = items[L], &i2 = items[L + 1];
      if (i2 < i1)
        swap (i1, i2);
      return;
    }

    if (R - L == 3) {
      Item &i1 = items[L], &i2 = items[L + 1], &i3 = items[L + 2];
      if (i2 < i1)
        swap (i1, i2);
      if (i3 < i2)
        swap (i2, i3);
      if (i2 < i1)
        swap (i1, i2);
      return;
    }

    (right ? right_ranges : left_ranges).push_back ({ L, R });
  }

  static inline uint32_t fast_rand32 () {
    rng ^= rng << 7;
    rng ^= rng >> 9;
    return (uint32_t)(rng >> 32);
  }

  void find_break () {
    if (items_are_sorted) {
      ws = 0;
      FOR (i, N) {
        if (items[i].d * items[i].w + ws <= W) {
          ws += items[i].d * items[i].w;
        } else {
          b = i;
          break;
        }
      }
      return;
    }

    ws = 0;

    if (cnt_rec) {
      left_ranges.clear ();
      right_ranges.clear ();

      auto new_n = remove_if (all (items), [] (auto &it) { return !it.d; }) - items.begin ();
      if (new_n != N)
        items.resize (N = new_n);
    }

    int left = 0, right = N;

    while (left < right) {
      if (right - left < 10) {
        sort (items.begin () + left, items.begin () + right);
        int m = left;
        while (m < right && ws + items[m].w * items[m].d <= W) {
          ws += items[m].w * items[m].d;
          m++;
        }
        b = m;
        return;
      }

      uint32_t x = fast_rand32 ();
      uint32_t shift = (uint64_t (x) * (right - left)) >> 32;
      int mid = left + shift;

      Item pivot = items[mid];
      swap (items[mid], items[left]);
      ll w_left = ws;

      int i = left, j = right;
      for (;;) {
        do {
          w_left += items[i].w * items[i].d;
          i++;
        } while (i < j && items[i] < pivot);
        do {
          j--;
        } while (i < j && pivot < items[j]);
        if (i >= j)
          break;
        swap (items[i], items[j]);
      }
      // pivot can be placed at position i - 1
      swap (items[left], items[i - 1]);

      if (w_left <= W) {
        ws = w_left;
        add_range (left, i - 1, false);
        left = i;
      } else {
        add_range (i, right, true);
        right = i - 1;
      }
    }

    b = left;
  }

  void apply_reduction () {
    reduction_left_end = next_l;
    reduction_right_begin = next_r;
    sorted_items = items;
    int cnt_red = 0;
    int j = 0;
    if (feature_flags.item_aggregation) {
      for (int i = 1; i < N; i++) {
        if (items[i].p == items[j].p && items[i].w == items[j].w && (i <= next_l || i > next_r)) {
          cnt_red += (bool)items[i].d;
          items[j].dr += items[i].dr;
          items[j].d += items[i].d;
          items[i].dr = items[i].d = 0;
        } else
          j = i;
      }
    }

    dmiddle.resize (SZ (original_items));
    FOR (i, SZ (items))
      dmiddle[items[i].id] = items[i].d;

    if (feature_flags.multiplicity_reduction) {
      // Hereafter j >= i, as it is the half multiplier
      j = 0;
      for (int i = 0; i <= next_l; ++i) {
        if (!items[i].d || (items[i].p & 1) || (items[i].w & 1))
          continue;

        ll half_p = items[i].p >> 1;
        ll half_w = items[i].w >> 1;

        while (j <= next_l
               && (items[j].d == 0 || DET (items[j].p, half_p, items[j].w, half_w) > 0
                   || (items[j].w > half_w && DET (items[j].p, half_p, items[j].w, half_w) == 0)))
          ++j;

        if (j <= next_l && items[j].w == half_w && items[j].p == half_p) {
          items[j].dr += 2 * items[i].dr;
          items[i].dr = 0;
          items[j].d += 2 * items[i].d;
          items[i].d = 0;
          cnt_red++;
        }
      }

      j = next_r;
      for (int i = next_r; i < N; ++i) {
        if (!items[i].d || (items[i].p & 1) || (items[i].w & 1))
          continue;

        ll half_p = items[i].p >> 1;
        ll half_w = items[i].w >> 1;

        while (j < N
               && (items[j].d == 0 || DET (items[j].p, half_p, items[j].w, half_w) > 0
                   || (items[j].w > half_w && DET (items[j].p, half_p, items[j].w, half_w) == 0)))
          ++j;

        if (j < N && items[j].w == half_w && items[j].p == half_p) {
          items[j].dr += 2 * items[i].dr;
          items[i].dr = 0;
          items[j].d += 2 * items[i].d;
          items[i].d = 0;
          cnt_red++;
        }
      }
    }

    if (cnt_red < 0.2 * N) {
      reduction_skipped = true;
      is_reduced = false;
      swap (items, sorted_items);
    } else {
      for (int i = next_r; i < N; i++)
        if (items[i].dr * items[i].w > W)
          items[i].dr = W / items[i].w;
    }
    return;
  }

  void undo_reduction (vi &solution) {
    auto undo_half_range = [&] (int L, int R) {
      if (L > R)
        return;

      int j = R;
      for (int i = R; i >= L; --i) {
        ll double_p = items[i].p << 1;
        ll double_w = items[i].w << 1;

        while (j >= L
               && (DET (items[j].p, double_p, items[j].w, double_w) < 0
                   || (items[j].w < double_w && DET (items[j].p, double_p, items[j].w, double_w) == 0)
                   || !dmiddle[items[j].id]))
          j--;
        if (j < L)
          break;

        if (items[j].w != double_w || items[j].p != double_p) {
          assert (solution[items[i].id] <= dmiddle[items[i].id]);
          continue;
        }
        assert (dmiddle[items[j].id] && j < i);
        if (solution[items[i].id] > dmiddle[items[i].id]) {
          int d = (solution[items[i].id] - dmiddle[items[i].id] + 1) >> 1;
          solution[items[j].id] += d;
          solution[items[i].id] -= d << 1;
          assert (solution[items[i].id] >= 0 && solution[items[i].id] <= dmiddle[items[i].id]);
        }
        if (i >= l_inc)
          l_inc = min (l_inc, j);
      }
    };

    auto undo_agg_range = [&] (int L, int R) {
      if (L >= R)
        return;
      for (int i = L; i < R; i++) {
        if (items[i].p == items[i + 1].p && items[i].w == items[i + 1].w) {
          if (solution[items[i].id] > items[i].d) {
            int d = solution[items[i].id] - items[i].d;
            solution[items[i].id] -= d;
            solution[items[i + 1].id] += d;
          }
          r_inc += i == r_inc;
        }
        assert (solution[items[i].id] <= items[i].d);
      }
      assert (solution[items[R].id] <= items[R].d);
    };

    int left_l = 0;
    int left_r = min (reduction_left_end, N - 1);
    int right_l = max (reduction_right_begin, 0);
    int right_r = N - 1;

    undo_half_range (right_l, right_r);
    undo_half_range (left_l, left_r);

    swap (items, sorted_items);

    undo_agg_range (left_l, left_r);
    undo_agg_range (right_l, right_r);
  }

  void preprocess () {
    p_fix = w_fix = 0;
    N = SZ (items);
    if (is_surrogate_run) {
      original_items.insert (original_items.end (), all (items));
      auto iter = remove_if (all (items), [] (auto it) { return !it.d; });
      if (iter - items.begin () != N) {
        N = iter - items.begin ();
        items.resize (N);
      }
    }
#pragma omp simd
    FOR (i, N) {
      if (items[i].d * items[i].w > W)
        items[i].d = W / items[i].w;
    }

    prod INF_prod = 2 * (W / best_item.w) * (prod)best_item.p;
    assert (INF_prod < LLONG_MAX);
    INF = INF_prod;
  }

  bool preparation () {
    FOR (i, N) {
      assert (items[i].d >= 0);
      items[i].dr = items[i].d;
    }
    div_state_counter = cnt_sr = cnt_heur = cnt_dom = 0;
    surrogate_is_opt = false;
    feasible_sol_val = -1;
    feasible_sol.clear ();
    candidates.clear ();
    cur_bit = SZMASK - 1;
    extended = improved = false;
    div_bound_weak = false;
    items_are_sorted = false;

    find_break ();

    ps = 0;
    FOR (i, b)
      ps += items[i].p * items[i].d;
    max_bin = W + ws;
    ll opt_bound = b == N ? ps : ps + (W - ws) * (prod)items[b].p / items[b].w;

    mask_inc = 0;
    fill (all (its_last), 0);
    fill (all (d_last), 0);
    l = b;
    next_l = l - 1;
    r = b - 1;
    next_r = r + 1;
    reduction_left_end = -1;
    reduction_right_begin = N;
    states.clear ();
    states.push_back (State (ps, ws, mask_inc));
    p_inc = w_inc = -1;
    check_if_can_update (states.back ());

    if (feature_flags.heuristic_try_to_extend)
      try_to_extend (true);
    improved = false;

    if (p_inc == opt_bound || initial_heuristics ())
      return true;

    if (improved)
      update_ranges_inc (true, true);

    div_sort_threshold = 5 * N * log2 (N);
    threshold_div_weak = N;
    threshold_sr = log2 (N) * N;
    threshold_heur = 10 * N;
    threshold_dom = 10 * N;
    threshold_can_gen = 10;
    assert (w_inc <= W);
    assert (2 * p_inc >= opt_bound);
    return false;
  }

  bool initial_heuristics () {
    int b_prev = b - 1;
    while (b_prev >= 0 && items[b_prev].d == 0)
      b_prev--;
    {
      ll rem = W - ws, best_p = 0;
      int best_i = -1, best_d = -1;

      for (int i = b; i < N; i++) {
        if (items[i].d && items[i].w <= rem && items[i].d * items[i].p > best_p) {
          int d = items[i].d == 1 ? 1 : min<ll> (items[i].d, rem / items[i].w);
          ll p = d * items[i].p;
          if (p > best_p) {
            best_p = p;
            best_i = i;
            best_d = d;
          }
        }
      }

      if (best_i != -1 && ps + best_p > p_inc) {
        State s (ps + best_p, ws + best_d * items[best_i].w, 1);
        its_last[0] = items[best_i].id;
        d_last[0] = best_d;

        check_if_can_update (s, b, best_i);
        d_last[0] = 0;

        if (W - w_inc == 0 && DET (items[b].p, items[b].w, items[best_i].p, items[best_i].w) == 0)
          return true;
      }
    }

    if (b_prev >= 0) {
      ll rem = W - ws + items[b_prev].w, best_p = 0;
      int best_i = -1, best_d = -1;

      for (int i = b; i < N; i++) {
        if (items[i].d && items[i].w <= rem && items[i].d * items[i].p > best_p) {
          int d = items[i].d == 1 ? 1 : min<ll> (items[i].d, rem / items[i].w);
          ll p = d * items[i].p;
          if (p > best_p) {
            best_p = p;
            best_i = i;
            best_d = d;
          }
        }
      }

      if (best_i != -1 && ps - items[b_prev].p + best_p > p_inc) {
        State s (ps - items[b_prev].p + best_p, ws - items[b_prev].w + best_d * items[best_i].w, 3);
        its_last[0] = items[b_prev].id;
        its_last[1] = items[best_i].id;
        d_last[0] = -1;
        d_last[1] = best_d;
        check_if_can_update (s, b_prev, best_i);
        d_last[0] = d_last[1] = 0;

        if (W - w_inc == 0 && DET (items[b_prev].p, items[b_prev].w, items[best_i].p, items[best_i].w) == 0)
          return true;
      }
    }

    {
      ll to_rem = ws + items[b].w - W, best_p = LLONG_MAX;
      int best_i = -1, best_d = -1;

      for (int i = b - 1; i >= 0; i--) {
        if (!items[i].d || items[i].w * items[i].d < to_rem)
          continue;

        int d = items[i].w >= to_rem ? 1 : (to_rem + items[i].w - 1) / items[i].w;
        ll p = d * items[i].p;

        if (p < best_p) {
          best_p = p;
          best_i = i;
          best_d = d;
        }
      }

      if (best_i != -1 && ps + items[b].p - best_p > p_inc) {
        State s (ps + items[b].p - best_p, ws + items[b].w - best_d * items[best_i].w, 3);
        its_last[0] = items[b].id;
        its_last[1] = items[best_i].id;
        d_last[0] = 1;
        d_last[1] = -best_d;
        check_if_can_update (s, b, best_i);
        d_last[0] = d_last[1] = 0;

        if (W - w_inc == 0 && DET (items[b].p, items[b].w, items[best_i].p, items[best_i].w) == 0)
          return true;
      }
    }

    return false;
  }

  // Surrogate relaxation helpers
  template <bool (*Cmp) (const Item &, const Item &)>
  static tuple<bool, ll, double> partial_ordering_sur (vector<Item> &its, ll m_bin, int k, ll W) {
    FOR (i, SZ (its))
      its[i].w += m_bin;

    ll wsum = 0;
    auto itp = partition (all (its), [] (const Item &it) { return it.w <= 0; });
    int l = itp - its.begin (), r = SZ (its), cur_card = 0, b = l;

    FOR (i, l)
      wsum += its[i].w * its[i].d, cur_card += its[i].d;

    assert (wsum <= W);

    while (l < r) {
      if (r - l <= 6) {
        for (int i = l + 1; i < r; i++) {
          int j = i;
          while (j > l && Cmp (its[j], its[j - 1])) {
            swap (its[j], its[j - 1]);
            j--;
          }
        }

        while (l < r && wsum + its[l].w * its[l].d <= W) {
          wsum += its[l].w * its[l].d;
          cur_card += its[l].d;
          l++;
        }
        break;
      }

      uint32_t x = fast_rand32 ();
      uint32_t shift = ((x * (uint64_t)(r - l)) >> 32);
      int m = l + shift;

      const Item pivot = its[m];
      swap (its[l], its[m]);

      ll w_left = wsum;
      int i = l, j = r, card_left = cur_card;
      for (;;) {
        do {
          w_left += its[i].w * its[i].d;
          card_left += its[i].d;
          i++;
        } while (i < j && Cmp (its[i], pivot));
        do {
          j--;
        } while (i < j && Cmp (pivot, its[j]));
        if (i >= j)
          break;
        swap (its[i], its[j]);
      }
      swap (its[l], its[i - 1]);

      if (w_left <= W) {
        wsum = w_left;
        cur_card = card_left;
        l = i;
      } else {
        r = i - 1;
      }
    }
    b = l;
    if (b < SZ (its))
      assert (its[b].w != 0);

    ll psum = 0;
    FOR (i, b)
      psum += its[i].p * its[i].d;

    if (b < SZ (its) && its[b].w <= (W - wsum)) {
      int d = min<ll> (its[b].d, (W - wsum) / its[b].w); // avoids overflow
      cur_card += d;
      wsum += d * its[b].w;
      psum += d * its[b].p;
    }

    ll ub = psum, grad;
    double ubf = psum;
    if (b < SZ (its)) {
      ub += (W - wsum) * (prod)its[b].p / its[b].w;
      ubf += (double)((W - wsum) * its[b].p) / its[b].w;
      grad = (k - cur_card) * its[b].w - (W - wsum);
      if (its[b].w < 0)
        grad *= -1;
    } else {
      grad = -1;
    }

    if (grad < 0)
      assert (cur_card > k || (cur_card == k && wsum < W));
    else
      assert (cur_card < k || (cur_card == k && wsum == W));

    FOR (i, SZ (its)) {
      its[i].w -= m_bin;
      assert (its[i].w > 0);
    }

    return make_tuple (grad > 0, ub, ubf);
  }

  template <bool (*Cmp) (const Item &, const Item &)>
  static pll solve_surrogate (vector<Item> &its, ll l_bin, ll u_bin, ll W, ll target, int k) {
    ll N_max = std::accumulate (all (its), 0LL, [] (ll acc, const Item &it) { return acc + it.d; });
    ll lambda = 0;
    pair<ll, double> best_bound (LLONG_MAX, 0);

    if (l_bin == 0 && u_bin > 0) {
      while (u_bin * (prod)N_max <= LLONG_MAX / 16) {
        ll m_bin = u_bin;
        auto [grad_pos, ub, ubf] = partial_ordering_sur<Cmp> (its, m_bin, k, W + k * m_bin);
        if (ub <= target)
          return make_pair (ub, m_bin);
        if (make_pair (ub, ubf) < best_bound) {
          lambda = m_bin;
          best_bound = make_pair (ub, ubf);
        }
        if (grad_pos) {
          u_bin = m_bin - 1;
          break;
        } else {
          l_bin = m_bin + 1;
          u_bin = 2 * l_bin;
        }
      }
    }

    while (l_bin <= u_bin) {
      ll m_bin = (l_bin + u_bin) >> 1;
      auto [grad_pos, ub, ubf] = partial_ordering_sur<Cmp> (its, m_bin, k, W + k * m_bin);
      if (ub <= target)
        return make_pair (ub, m_bin);
      if (make_pair (ub, ubf) < best_bound) {
        lambda = m_bin;
        best_bound = make_pair (ub, ubf);
      }
      if (grad_pos)
        u_bin = m_bin - 1;
      else
        l_bin = m_bin + 1;
    }
    return make_pair (best_bound.first, lambda);
  }

  static int compute_max_items (vector<Item> &its, ll W) {
    int l = 0, r = SZ (its), cur_card = 0;
    ll wsum = 0;

    while (l < r) {
      if (r - l <= 6) {
        for (int i = l + 1; i < r; i++) {
          int j = i;
          while (j > l && its[j].w < its[j - 1].w) {
            swap (its[j], its[j - 1]);
            j--;
          }
        }

        while (l < r && wsum + its[l].w * its[l].d <= W) {
          wsum += its[l].w * its[l].d;
          cur_card += its[l].d;
          l++;
        }
        break;
      }

      uint32_t x = fast_rand32 ();
      uint32_t shift = ((x * (uint64_t)(r - l)) >> 32);
      int m = l + shift;

      const Item pivot = its[m];
      swap (its[l], its[m]);

      ll w_left = wsum;
      int i = l, j = r, card_left = cur_card;
      for (;;) {
        do {
          w_left += its[i].w * its[i].d;
          card_left += its[i].d;
          i++;
        } while (i < j && its[i].w < pivot.w);
        do {
          j--;
        } while (i < j && pivot.w < its[j].w);
        if (i >= j)
          break;
        swap (its[i], its[j]);
      }
      swap (its[l], its[i - 1]);

      if (w_left <= W) {
        wsum = w_left;
        cur_card = card_left;
        l = i;
      } else {
        r = i - 1;
      }
    }
    int b = l;

    if (b < SZ (its) && its[b].w <= (W - wsum)) {
      cur_card += (W - wsum) / its[b].w;
    }

    return cur_card;
  }

  static int compute_min_items (vector<Item> &its, ll P) {
    int l = 0, r = SZ (its), cur_card = 0;
    ll psum = 0;

    while (l < r) {
      if (r - l <= 6) {
        for (int i = l + 1; i < r; i++) {
          int j = i;
          while (j > l && its[j].p > its[j - 1].p) {
            swap (its[j], its[j - 1]);
            j--;
          }
        }

        while (l < r && psum + its[l].p * its[l].d <= P) {
          psum += its[l].p * its[l].d;
          cur_card += its[l].d;
          l++;
        }
        break;
      }

      uint32_t x = fast_rand32 ();
      uint32_t shift = ((x * (uint64_t)(r - l)) >> 32);
      int m = l + shift;

      const Item pivot = its[m];
      swap (its[l], its[m]);

      ll p_left = psum;
      int i = l, j = r, card_left = cur_card;
      for (;;) {
        do {
          p_left += its[i].p * its[i].d;
          card_left += its[i].d;
          i++;
        } while (i < j && its[i].p > pivot.p);
        do {
          j--;
        } while (i < j && pivot.p > its[j].p);
        if (i >= j)
          break;
        swap (its[i], its[j]);
      }
      swap (its[l], its[i - 1]);

      if (p_left <= P) {
        psum = p_left;
        cur_card = card_left;
        l = i;
      } else {
        r = i - 1;
      }
    }
    int b = l;

    if (b < SZ (its) && its[b].p <= (P - psum)) {
      cur_card += (P - psum) / its[b].p;
    }

    return cur_card;
  }

  bool solve_integer_surrogate (Candidate &cand, ll cnt_d_budget, ll &obj, bool &feasible, ll &cnt_d_used) {
    assert (p_fix == 0);
    if (!cand.started) {
      cand.started = true;
      cand.solver = make_shared<Solver> (SZ (items), true);
      cand.solver->items = original_items;
      cand.solver->best_item = best_item;
      ll W2 = W + cand.lambda * cand.k;
      ll p_to_add = 0;
#pragma omp simd reduction(+ : W2, p_to_add)
      FOR (i, N) {
        auto &it = items[i];
        auto &lr_it = cand.solver->items[it.id];
        lr_it.w += cand.lambda;
        if (lr_it.w <= 0) {
          W2 -= lr_it.w * lr_it.d;
          p_to_add += lr_it.p * lr_it.d;
          lr_it.val = lr_it.d;
          lr_it.d = lr_it.dr = 0;
        } else {
          lr_it.d = lr_it.dr = it.d;
        }
      }
      cand.W2 = W2;
      cand.p_to_add = p_to_add;
    }
    // Assume p_fix is zero
    // We are only interested if relaxation has solution at least equals to incumbent
    cand.solver->lb = max (cand.solver->lb, p_inc - cand.p_to_add);
    ll cnt_d_before = cand.solver->cnt_d_expand;
    bool paused = false;
    ll lr_opt = cand.solver->Solve (cand.W2, cand.p_to_add, cnt_d_budget, &paused);
    ll cnt_d_after = cand.solver->cnt_d_expand;
    assert (cnt_d_after - cnt_d_before >= 0);
    cnt_d_used = cnt_d_after - cnt_d_before;

    if (paused)
      return false;

    if (lr_opt == -1) {
      obj = LLONG_MAX;
      feasible = false;
      return true;
    }

    int cnt_num_its = 0;
    ll psum = 0, wsum = 0;
    auto &its = cand.solver->items;
    for (auto &it : its) {
      cnt_num_its += it.val;
      psum += it.val * it.p;
      wsum += it.val * it.w;
    }
    assert (psum == lr_opt && wsum <= W + cand.lambda * cand.k);

    if (cnt_num_its == cand.k && lr_opt >= p_inc) {
      int max_id = max_element (all (its), [&] (const Item &it1, const Item &it2) { return it1.id < it2.id; })->id;
      cand.sol.assign (max_id + 1, 0);

      for (auto &it : its)
        if (it.id != -1) {
          cand.sol[it.id] += it.val;
        } else
          assert (it.val == 0);

      if (verbose)
        cout << "SR Solution is Feasible: " << lr_opt << "\n";
      p_inc = lr_opt;
    }

    obj = lr_opt;
    feasible = cnt_num_its == cand.k;
    return true;
  }

  ll compute_break_solution_cnt;
  ll compute_break_solution_wsum;

  pair<int, ll> compute_break_solution () {
    int b_idx = 0;
    ll wsum = 0;

    for (auto &it : items) {
      b_idx += it.d;
      wsum += it.d * it.w;
      if (wsum > W) {
        while (wsum > W)
          b_idx--, wsum -= it.w;
        break;
      }
    }
    return { b_idx + 1, wsum };
  }

  static inline ll compute_initial_max_lambda (const vector<Item> &its) {
    return max_element (all (its), [] (const auto &a, const auto &b) { return a.p < b.p; })->p;
  }

  static inline ll compute_initial_min_lambda (const vector<Item> &its) {
    return -max_element (all (its), [] (const auto &a, const auto &b) { return a.w < b.w; })->w;
  }

  static inline bool item_compare_smaller (const Item &a, const Item &b) {
    prod det = (prod)a.p * b.w - (prod)b.p * a.w;
    if (det != 0)
      return det > 0;
    return a.w < b.w;
  }

  static inline bool item_compare_bigger (const Item &a, const Item &b) {
    prod det = (prod)a.p * b.w - (prod)b.p * a.w;
    if (det != 0)
      return det > 0;
    return a.w > b.w;
  }

  static pll max_min_diff (const vector<Item> &its) {
    ll min_diff = its[0].p - its[0].w, max_diff = min_diff;
    FOR (i, SZ (its)) {
      min_diff = min (min_diff, its[i].p - its[i].w);
      max_diff = max (max_diff, its[i].p - its[i].w);
    }
    return { min_diff, max_diff };
  }

  pair<bool, ll> middle_is_opt (vector<Item> &its, ll s, int card) {
    auto [rp1, ub1, ubf1] = partial_ordering_sur<item_compare_smaller> (its, s - 1, card, W + card * (s - 1));
    auto [rp2, ub2, ubf2] = partial_ordering_sur<item_compare_smaller> (its, s, card, W + card * s);
    auto [rp3, ub3, ubf3] = partial_ordering_sur<item_compare_smaller> (its, s + 1, card, W + card * (s + 1));
    return make_pair (make_pair (ub2, ubf2) < make_pair (ub1, ubf1) && make_pair (ub2, ubf2) < make_pair (ub3, ubf3),
                      ub2);
  }

  ll cardinality_max (vector<Item> &its, int card) {
    const auto [min_diff, max_diff] = max_min_diff (its);

    if (min_diff == max_diff && max_diff >= 0) {
      auto [opt, bound] = middle_is_opt (its, min_diff, card);
      if (opt)
        return bound;
    }
    auto [bound, lambda]
        = solve_surrogate<item_compare_smaller> (its, 0, compute_initial_max_lambda (its), W, p_inc, card);

    if (bound > p_inc)
      candidates.push_back ({ bound, lambda, 1, card, vi () });
    return bound;
  }

  ll cardinality_min (vector<Item> &its, int card) {
    const auto [min_diff, max_diff] = max_min_diff (its);
    if (min_diff == max_diff && max_diff <= 0) {
      auto [opt, bound] = middle_is_opt (its, min_diff, card);
      if (opt)
        return bound;
    }
    auto [bound, lambda]
        = solve_surrogate<item_compare_smaller> (its, compute_initial_min_lambda (its), 0, W, p_inc, card);

    if (bound > p_inc)
      candidates.push_back ({ bound, lambda, 2, card, vi () });
    return bound;
  }

  bool solve_integer_surrogate_candidates (ll cnt_d_budget, ll &best_bound, ll &cnt_d_used) {
    if (verbose)
      cout << "Running Integer SR candidates - Time:" << give_time () << '\n';
    assert (!candidates.empty ());
    if (!is_sorted (all (candidates)))
      sort (all (candidates));

    ll budget_left = cnt_d_budget;
    bool completed = true;
    cnt_d_used = 0;
    best_bound = -1;
    for (auto &cand : candidates) {
      if (!cand.valid)
        continue;
      if (cand.bound <= p_inc) {
        cand.valid = 0;
        cand.done = true;
        cand.started = false;
        cand.solver.reset ();
        continue;
      }
      if (cand.done)
        continue;
      if (budget_left <= 0) {
        completed = false;
        break;
      }

      ll obj = -1, used = 0;
      bool feasible = false;
      bool finished = solve_integer_surrogate (cand, budget_left, obj, feasible, used);
      cnt_d_used += used;
      budget_left -= used;

      if (!finished) {
        completed = false;
        break;
      }

      cand.obj = obj;
      cand.feasible = feasible;
      cand.done = true;
      cand.started = false;
      cand.solver.reset ();
    }

    if (completed) {
      for (const auto &cand : candidates) {
        if (cand.valid && cand.bound > p_inc && !cand.done) {
          completed = false;
          break;
        }
      }
    }

    if (!completed)
      return false;

    best_bound = LLONG_MIN;
    for (const auto &cand : candidates)
      if (cand.valid)
        best_bound = max (best_bound, cand.obj);

    for (auto &cand : candidates) {
      if (cand.feasible && cand.obj == p_inc) {
        if (best_bound == p_inc) {
          surrogate_is_opt = true;
          for (int i = 0; i < SZ (cand.sol); i++)
            original_items[i].val += cand.sol[i];
        } else {
          feasible_sol_val = p_inc;
          swap (cand.sol, feasible_sol);
        }
        break;
      }
    }

    if (verbose)
      cout << "Returning from Integer SR candidates - Time:" << give_time () << '\n';

    return true;
  }

  ll solve_linear_surrogate () {
    auto [cnt_b, wsum] = compute_break_solution ();
    auto its = items;

    int max_card = compute_max_items (its, W);
    int min_card = compute_min_items (its, p_inc);
    ll ret_bound = -1;

    if (cnt_b == max_card + 1)
      ret_bound = cardinality_max (its, max_card);

    if (ret_bound == -1 && cnt_b == min_card)
      ret_bound = cardinality_min (its, min_card);

    if (ret_bound == -1 && cnt_b >= max_card - DIFF_MAX_CARD)
      ret_bound = max (cardinality_max (its, cnt_b - 1), cardinality_min (its, cnt_b));

    if (ret_bound == -1 && cnt_b <= min_card + 1 + DIFF_MIN_CARD)
      ret_bound = max (cardinality_max (its, cnt_b - 1), cardinality_min (its, cnt_b));

    if (ret_bound == -1)
      return LLONG_MAX;

    for (const auto &cand : candidates) {
      if (cand.lambda == 0) {
        candidates.clear ();
        break;
      }
    }
    return ret_bound;
  }

  inline ll claim_surrogate_budget () {
    if (is_surrogate_run || candidates.empty ())
      return 0;

    if (surrogate_budget > 0)
      return surrogate_budget;

    while (cnt_d_expand >= surrogate_next_batch) {
      surrogate_budget += surrogate_next_batch / surrogate_next_batch_div;
      surrogate_next_batch *= 2;
      surrogate_next_batch_div = min (surrogate_next_batch_div + 1, 10);
    }

    return surrogate_budget;
  }

  inline bool run_integer_surrogate_step () {
    if (SZ (states) <= MIN_STATES_SR || candidates.empty () || is_surrogate_run)
      return false;

    ll surrogate_chunk_budget = claim_surrogate_budget ();
    if (surrogate_chunk_budget <= 0)
      return false;

    ll sr_best_bound = -1, sr_cnt_d_used = 0;
    bool sr_completed = solve_integer_surrogate_candidates (surrogate_chunk_budget, sr_best_bound, sr_cnt_d_used);
    surrogate_budget -= sr_cnt_d_used;
    if (!sr_completed)
      return false;

    solve_run_fc_bound = sr_best_bound;
    candidates.clear ();
    return surrogate_is_opt;
  }

  // Bounds and pruning
  void divisibility_bound_weak () {
    ll gap = DET (lb - ps, W - ws, items[b].p, items[b].w);
    ll wsum = 0, g = 0;
    FOR (i, N) {
      if (i < b && DET (-items[i].p, -items[i].w, items[b].p, items[b].w) < gap) {
        wsum += items[i].w * items[i].d;
        continue;
      }
      if ((i > b) && DET (items[i].p, items[i].w, items[b].p, items[b].w) < gap) {
        continue;
      }
      g = gcd (g, items[i].w);
      if (g == 1)
        return;
    }
    W = wsum + g * ((W - wsum) / g);
  }

  void divisibility_bound () {
    if (!feature_flags.divisibility_bound)
      return;

    int lm = b, rm = b - 1;
    while (lm - 1 >= 0
           && (!items[lm - 1].dr || items[lm - 1].p * (prod)items[b].w == items[b].p * (prod)items[lm - 1].w))
      lm--;
    while (rm + 1 < N
           && (!items[rm + 1].dr || items[rm + 1].p * (prod)items[b].w == items[b].p * (prod)items[rm + 1].w))
      rm++;

    if (rm != N - 1)
      return;

    int g = 0;
    for (int i = lm; i <= rm && g != 1; i++)
      g = gcd (g, items[i].dr ? items[i].w : 0);

    if (g == 1)
      return;
    assert (g != 0);

    ll psum = 0, wsum = 0;
    FOR (i, lm)
      psum += items[i].d * items[i].p, wsum += items[i].d * items[i].w;

    for (int i = lm; i < b; i++)
      if (!items[i].dr)
        psum += items[i].d * items[i].p, wsum += items[i].d * items[i].w;

    ll p = items[b].p / gcd (items[b].p, items[b].w);
    ll w = items[b].w / gcd (items[b].p, items[b].w);
    ll res = W - wsum;

    bool more_than_two = false;

    FOR (i, lm) {
      if (!items[i].dr)
        continue;
      bool can = DET (lb - (psum - 2 * items[i].p), res + 2 * items[i].w, p, w) <= 0;
      more_than_two |= can;
    }
    if (more_than_two)
      return;

    bool all_fixed = true;
    FOR (i, lm) {
      if (!items[i].dr)
        continue;

      bool can = DET (lb - (psum - items[i].p), res + items[i].w, p, w) <= 0;
      if (can) {
        ll res2 = W - wsum + items[i].w;
        res2 -= res2 % g;

        can = DET (lb - (psum - items[i].p), res2, p, w) <= 0;
      }
      if (!can) {
        decrease_max_bin (items[i].dr * items[i].w);
        items[i].dr = 0;
      } else
        all_fixed = false;
    }
    if (!all_fixed)
      return;
    W -= (W - wsum) % g;
  }

  bool can_prune (int i, bool right) {
    if (!items[i].dr)
      return true;
    bool has_chance = !right ? DET (ps - lb - items[i].p, -(W - ws) - items[i].w, items[b].p, items[b].w) >= 0
                             : DET (ps - lb + items[i].p, -(W - ws) + items[i].w, items[b].p, items[b].w) >= 0;
    if (!has_chance) {
      if (!right)
        decrease_max_bin (items[i].dr * items[i].w);
      items[i].dr = 0;
      return true;
    }
    return false;
  }

  void tight_demand (int i, bool right) {
    assert (items[i].dr);
    if (items[i].p * (prod)items[b].w == items[b].p * (prod)items[i].w)
      return;

    int old_dr = items[i].dr;
    items[i].dr = max<int> (
        0, min<ll> (items[i].d, DET (lb - ps, W - ws, items[b].p, items[b].w)
                                    / ((right ? 1 : -1) * DET (items[i].p, items[i].w, items[b].p, items[b].w))));

    if (!right && old_dr != items[i].dr)
      decrease_max_bin ((old_dr - items[i].dr) * items[i].w);

    assert (items[i].dr);
  }

  // Overoptimization to try to skip expand routine
  bool can_generate_state (int i, bool right, bool beforeExpand, ll &min_req) {
    const ll p = right ? items[i].p : -items[i].p;
    const ll w = right ? items[i].w : -items[i].w;

    int lc = (right || (!right && !beforeExpand)) ? NEXT_L : l;
    int rc = (!right || (right && !beforeExpand)) ? NEXT_R : r;

    const ll pl1 = lc >= 0 ? items[lc].p : INF, wl1 = lc >= 0 ? items[lc].w : 1;
    const ll pr1 = rc < N ? items[rc].p : 0, wr1 = rc < N ? items[rc].w : 1;

    int ss = SZ (states);
    if (ss == 0)
      return false;

    const State *st = states.data ();
    auto cmp_w = [] (const State &e1, const State &e2) { return e1.w < e2.w; };

    if (st[ss - 1].w + w > max_bin) {
      ss = upper_bound (st, st + ss, State (-1, max_bin - w, 0), cmp_w) - st;
      if (ss == 0)
        return false;
    }

    int split = ss;
    if (st[ss - 1].w + w >= W)
      split = lower_bound (st, st + ss, State (-1, W - w, 0), cmp_w) - st;

    int pi = right ? upper_bound (st, st + ss, State (-1, st[0].w + w, 0), cmp_w) - st - 1 : -1;

    for (int pj = 0; pj < split; pj++) {
      const ll cand_w = st[pj].w + w;
      const ll cand_p = st[pj].p + p;

      while (pi + 1 < ss && st[pi + 1].w <= cand_w)
        pi++;

      if ((pi >= 0 && cand_p <= st[pi].p) || DET (lb - cand_p, W - cand_w, pr1, wr1) > 0)
        continue;

      min_req = cand_w - w;
      return true;
    }

    for (int pj = split; pj < ss; pj++) {
      const ll cand_w = st[pj].w + w;
      const ll cand_p = st[pj].p + p;

      while (pi + 1 < ss && st[pi + 1].w <= cand_w)
        pi++;

      if ((pi >= 0 && cand_p <= st[pi].p) || DET (lb - cand_p, W - cand_w, pl1, wl1) > 0)
        continue;

      min_req = cand_w - w;
      return true;
    }

    return false;
  }

  void inline check_if_can_update (State &s, int cur_l = -1, int cur_r = -1) {
    if (s.w <= W && s.p > p_inc - (w_inc > s.w)) {
      div_bound_weak &= s.p <= p_inc;
      p_inc = s.p;
      lb = max (lb, p_inc + 1);
      w_inc = s.w;
      l_inc = cur_l != -1 ? cur_l : l;
      r_inc = cur_r != -1 ? cur_r : r;
      mask_inc = s.mask;
      its_inc = its_last;
      d_inc = d_last;
      extended = false;
      improved = true;
      inc_was_reduced = is_reduced;
    }
  }

  void update_ranges_inc (bool left, bool right) {
    if (left)
      for (auto rg : left_ranges)
        if (rg.l <= l_inc && l_inc < rg.r) {
          l_inc = rg.l;
          break;
        }
    if (right)
      for (auto rg : right_ranges)
        if (rg.l <= r_inc && r_inc < rg.r) {
          r_inc = rg.r;
          break;
        }
  }

  void inline try_to_extend (bool force = false) {
    if (w_inc == W || (!inc_was_reduced && is_reduced))
      return void (extended = true);

    if (force || (!extended && SZ (states) >= N)) {
      extended = true;
      bool updated = false;
      for (int h = max (r, r_inc) + 1; h < N && w_inc < W; h++) {
        if (items[h].w <= W - w_inc && items[h].d) {
          improved = true;

          int d = min<ll> (items[h].d, (W - w_inc) / items[h].w);
          p_inc += d * items[h].p;
          lb = max (lb, p_inc + 1);
          w_inc += d * items[h].w;
          // Get first non-used position
          int temp_bit = nextFreeBit (mask_inc);
          its_inc[temp_bit] = items[h].id;
          d_inc[temp_bit] = d;
          mask_inc |= (((mask_data)1) << temp_bit);
          updated = true;
          r_inc = h;
          inc_was_reduced = is_reduced;
        }
      }
      if (updated)
        update_ranges_inc (false, true);
    }
  }

  void fix_by_dominance (int i, bool right, int any_keep) {
    ll min_req = 0;
    int dom_its = 0;
    if (right) {
      vi dom;
      for (int j = i + 1; j < N; j++)
        if (!can_prune (j, true) && items[j].w >= items[i].w && items[j].p <= items[i].p * (items[j].w / items[i].w))
          dom.push_back (j);
      if (!any_keep || (SZ (dom) > 2 && !can_generate_state (i, true, false, min_req))) {
        for (int j : dom) {
          items[j].dr = 0;
        }
        dom_its = SZ (dom);
      } else {
        assert (any_keep > 0);
        for (int j : dom) {
          if (min_req + items[j].w - ((items[j].w / items[i].w) - 1) * items[i].w > max_bin) {
            items[j].dr = 0;
            dom_its++;
          }
        }
      }
    } else {
      vi dom;
      for (int j = i - 1; j >= 0; j--)
        if (!can_prune (j, false) && items[j].w <= items[i].w
            && items[j].p >= items[i].p * ((items[i].w + items[j].w - 1) / items[i].w))
          dom.push_back (j);
      if (SZ (dom) > 2 && !can_generate_state (i, false, false, min_req)) {
        for (int j : dom) {
          decrease_max_bin (items[j].dr * items[j].w);
          items[j].dr = 0;
        }
        dom_its = SZ (dom);
      }
    }
    if (verbose && dom_its)
      cout << "Any: " << any_keep << " Percent: " << any_keep * 1.0 / SZ (states) << " Dom: " << dom_its << '\n';
  }

  ll compute_gap (int lc, int rc) {
    ll pl1 = lc >= 0 ? items[lc].p : INF, wl1 = lc >= 0 ? items[lc].w : 1;
    ll pr1 = rc < N ? items[rc].p : 0, wr1 = rc < N ? items[rc].w : 1;
    ll gap = 0;
    for (auto si : states) {
      ll rem = W - si.w;
      if (rem > 0) {
        ll ub = si.p + rem * (prod)pr1 / wr1;
        gap = max (gap, ub - p_inc);
      } else {
        ll ub = si.p + rem * (prod)pl1 / wl1;
        if ((-rem * (prod)pl1) % wl1)
          ub--;
        gap = max (gap, ub - p_inc);
      }
    }
    return gap;
  }

  bool guard_expand_limits (int lc, int rc, ll cnt_d) {
    if (2.3 * SZ (states) > MAX_MEMORY) {
      if (is_surrogate_run)
        return false;
      ll inc_value = (p_fix == 0 ? p_fix + p_inc : last_inc);
      ll gap_abs = p_fix == 0 ? compute_gap (lc, rc) : 0;
      cout << "MLE " << inc_value << ' ' << gap_abs << ' ' << give_time () << '\n';
      exit (0);
    }
    ll target = max (1e-4 * N * W, 1e6);
    if (cnt_d > min ((ll)5e8, target)) {
      if (is_surrogate_run && cnt_d > target)
        return false;
      double elapsed = give_time ();
      if (elapsed > TIME_LIMIT) {
        if (is_surrogate_run)
          return false;
        ll inc_value = (p_fix == 0 ? p_fix + p_inc : last_inc);
        ll gap_abs = p_fix == 0 ? compute_gap (lc, rc) : 0;
        cout << "TLE " << inc_value << ' ' << gap_abs << ' ' << elapsed << '\n';
        exit (0);
      }
    }
    return true;
  }

  bool expand (int i, bool right) {
    assert (items[i].dr != -1);
    int any_keep = 0;
    zero_on_first_iter = false;
    improved = false;

    ll p_suffix = 2 * lb + 10;
    if (feature_flags.completion_features) {
      p_suffix = right ? items[i].p * items[i].dr : 0;
      if (SZ (states) > 5 * (N - next_r)) {
        for (int h = next_r; h < N; h++) {
          p_suffix += items[h].p * items[h].dr;
          if (p_suffix > 2 * lb + 10)
            break;
        }
      } else
        p_suffix += 2 * lb + 10;
    }

    for (int multi = 1, d = items[i].dr; d > 0; multi <<= 1) {
      bool is_first_multi_iter = (multi == 1);
      int pi = 0, pj = 0;

      if (multi > d)
        multi = d;
      ll p = right ? (items[i].p * multi) : -(items[i].p * multi);
      ll w = right ? (items[i].w * multi) : -(items[i].w * multi);
      d -= multi;
      if (!right)
        decrease_max_bin (multi * items[i].w);
      else if (feature_flags.completion_features)
        p_suffix -= multi * items[i].p;
      assert (p_suffix >= 0);

      cur_bit = (cur_bit + 1 == SZMASK ? 0 : cur_bit + 1);
      mask_data free_mask = ~mask_inc;
      if (free_mask) {
        mask_data right_mask = free_mask & (~(mask_data)0 << cur_bit);
        cur_bit = __builtin_ctzll (right_mask ? right_mask : free_mask);
        assert ((mask_inc & ((mask_data)1 << cur_bit)) == 0);
      }
      mask_data mask1 = (((mask_data)1) << cur_bit), mask0 = ~mask1;
      its_last[cur_bit] = items[i].id;
      d_last[cur_bit] = right ? multi : -multi;
      int lc = (right || (!right && d == 0)) ? NEXT_L : l;
      int rc = (!right || (right && d == 0)) ? NEXT_R : r;

      ll pl1 = lc >= 0 ? items[lc].p : INF, wl1 = lc >= 0 ? items[lc].w : 1;
      ll pr1 = rc < N ? items[rc].p : 0, wr1 = rc < N ? items[rc].w : 1;

      if (!guard_expand_limits (lc, rc, cnt_d_expand))
        return false;

      unsigned long next_size = min (2LL * SZ (states) + 2, (ll)MAX_MEMORY - SZ (states));

      next_states.clear ();
      if (next_states.capacity () < 1.5 * SZ (states) && next_states.capacity () < next_size)
        next_states.reserve (next_size);
      next_states.push_back (State (p_inc - p_suffix, 3 * W, 0));
      int ss = SZ (states);
      states.push_back (State (-1, 3 * W, 0));
      int any_bound = any_keep = 0;
      bool last = false;
      while (pi < ss || pj < ss) {
        // assert(pi <= ss && pj <= ss);
        auto &si = states[pi];
        auto &sj = states[pj];
        auto &sk = next_states.back ();
        if (si.w <= sj.w + w) {
          if (si.p > sk.p) {
            ll rem = W - si.w;
            bool can;
            if (rem > 0)
              can = DET (lb - si.p, rem, pr1, wr1) <= 0;
            else
              can = DET (lb - si.p, rem, pl1, wl1) <= 0;
            if (can) {
              si.mask &= mask0;
              if (si.w > sk.w) {
                next_states.push_back (si);
              } else {
                sk = si;
                any_keep -= last;
              }
              last = false;
            }
          }
          pi++;
        } else {
          if (sj.w + w > max_bin)
            break;
          if (sj.p + p > sk.p) {
            ll rem = W - sj.w - w;
            bool can;
            if (rem > 0)
              can = DET (lb - sj.p - p, rem, pr1, wr1) <= 0;
            else
              can = DET (lb - sj.p - p, rem, pl1, wl1) <= 0;
            any_bound += can;
            if (can) {
              any_keep++;
              last = true;
              if (sj.w + w > sk.w)
                next_states.push_back (State (sj.p + p, sj.w + w, sj.mask | mask1));
              else
                sk = State (sj.p + p, sj.w + w, sj.mask | mask1);
              check_if_can_update (next_states.back ());
            }
          }
          pj++;
        }
      }
      div_state_counter += SZ (next_states);
      cnt_sr += SZ (next_states);
      cnt_heur += SZ (next_states);
      cnt_dom += SZ (next_states);
      if (any_keep == 0)
        cur_bit = (cur_bit == 0 ? SZMASK - 1 : cur_bit - 1);
      while (!next_states.empty () && next_states.back ().w > max_bin)
        next_states.pop_back ();
      if (!next_states.empty ())
        assert (next_states[0].w != 3 * W);
      swap (states, next_states);
      if (verbose)
        cout << "AnyKeep: " << any_keep << " Any-Bound: " << any_bound << endl;
      if (any_keep == 0) {
        zero_on_first_iter |= is_first_multi_iter;
        if (feature_flags.skip_nexts) {
          if (!right)
            decrease_max_bin (d * items[i].w);
          break;
        }
      }
    }
    if (feature_flags.heuristic_try_to_extend)
      try_to_extend ();

    if (verbose && improved)
      cout << p_inc << ' ' << w_inc << '\n';

    if (feature_flags.fix_by_dominance && cnt_dom > threshold_dom && items_are_sorted) {
      cnt_dom = 0;
      fix_by_dominance (i, right, any_keep);
    }

    cnt_d_expand += SZ (states);
    if (verbose)
      cout << "D: " << SZ (states) << " CNTD: " << cnt_d_expand << " R:" << right << " i: " << i << ' ' << items[i].p
           << ' ' << items[i].w << '\n';

    assert (max_bin >= W);
    return true;
  }

  // Local improvement heuristics
  void improve_lb () {
    if (states.empty ())
      return;
    improved = false;
    bool is_only_left = r == N;
    ll min_p = LLONG_MAX;
    if (is_only_left && NEXT_L >= 0) {
      for (int i = NEXT_L; i >= 0; i--)
        if (items[i].dr)
          min_p = min (min_p, items[i].p);
    }

    for (int i = NEXT_L; i >= 0; i--) {
      if (items[i].dr) {
        auto iter = upper_bound (all (states), State (-1, items[i].w + W, 0),
                                 [] (const auto &e1, const auto &e2) { return e1.w < e2.w; });
        if (iter == states.begin ())
          continue;
        iter = prev (iter);
        State &s = *iter;
        if (s.p - items[i].p > p_inc) {
          assert (s.w - items[i].w <= W);

          int temp_bit = nextFreeBit (s.mask);
          int t_it = its_last[temp_bit];
          its_last[temp_bit] = items[i].id;
          int d_it = d_last[temp_bit];
          d_last[temp_bit] = -1;
          State improv (s.p - items[i].p, s.w - items[i].w, s.mask | (((mask_data)1) << temp_bit));
          check_if_can_update (improv, i);
          its_last[temp_bit] = t_it;
          d_last[temp_bit] = d_it;
        }
        if (is_only_left && states.back ().p - min_p - items[i].p <= p_inc) {
          decrease_max_bin (items[i].dr * items[i].w);
          items[i].dr = 0;
        }
      }
    }

    for (int i = NEXT_R; i < N; i++) {
      if (items[i].dr) {
        auto iter = upper_bound (all (states), State (-1, W - items[i].w, 0),
                                 [] (const auto &e1, const auto &e2) { return e1.w < e2.w; });
        if (iter == states.begin ())
          continue;
        iter = prev (iter);
        State &s = *iter;
        if (s.p + items[i].p > p_inc) {
          assert (s.w + items[i].w <= W);

          int temp_bit = nextFreeBit (s.mask);
          int t_it = its_last[temp_bit];
          its_last[temp_bit] = items[i].id;
          int d_it = d_last[temp_bit];
          d_last[temp_bit] = 1;
          State improv (s.p + items[i].p, s.w + items[i].w, s.mask | (((mask_data)1) << temp_bit));
          check_if_can_update (improv, -1, i);
          its_last[temp_bit] = t_it;
          d_last[temp_bit] = d_it;
        }
      }
    }
    if (feature_flags.heuristic_subset && SZ (states) >= N * N)
      subset_heuristic ();

    if (feature_flags.heuristic_two_opt && SZ (states) >= (l + 1) * (N - r) * log (SZ (states)))
      two_optimal ();
    if (improved)
      update_ranges_inc (true, true);
  }

  void improve_lb_sample () {
    int samples = ceil (SZ (states) / 50.0), BLOCK_SIZE = N / samples;
    if (BLOCK_SIZE < 3)
      return;
    improved = false;
    int BLOCK_SIZE_L = min (NEXT_L + 1, BLOCK_SIZE);
    for (int h = NEXT_L; h >= 0 && BLOCK_SIZE_L > 2; h -= BLOCK_SIZE_L) {
      int i = max<int> (0, h - fast_rand32 () % BLOCK_SIZE_L);
      if (items[i].dr) {
        auto iter = upper_bound (all (states), State (-1, items[i].w + W, 0),
                                 [] (const auto &e1, const auto &e2) { return e1.w < e2.w; });
        if (iter == states.begin ())
          continue;
        iter = prev (iter);
        State &s = *iter;
        if (s.p - items[i].p > p_inc) {
          assert (s.w - items[i].w <= W);

          int temp_bit = nextFreeBit (s.mask);
          int t_it = its_last[temp_bit];
          its_last[temp_bit] = items[i].id;
          int d_it = d_last[temp_bit];
          d_last[temp_bit] = -1;
          State improv (s.p - items[i].p, s.w - items[i].w, s.mask | (((mask_data)1) << temp_bit));
          check_if_can_update (improv, i);
          its_last[temp_bit] = t_it;
          d_last[temp_bit] = d_it;
        }
      }
    }

    int BLOCK_SIZE_R = min (N - NEXT_R + 1, BLOCK_SIZE);
    for (int h = NEXT_R; h < N && BLOCK_SIZE_R > 2; h += BLOCK_SIZE_R) {
      int i = min<int> (N - 1, h + fast_rand32 () % BLOCK_SIZE_R);
      if (items[i].dr) {
        auto iter = upper_bound (all (states), State (-1, W - items[i].w, 0),
                                 [] (const auto &e1, const auto &e2) { return e1.w < e2.w; });
        if (iter == states.begin ())
          continue;
        iter = prev (iter);
        State &s = *iter;
        if (s.p + items[i].p > p_inc) {
          assert (s.w + items[i].w <= W);

          int temp_bit = nextFreeBit (s.mask);
          int t_it = its_last[temp_bit];
          its_last[temp_bit] = items[i].id;
          int d_it = d_last[temp_bit];
          d_last[temp_bit] = 1;
          State improv (s.p + items[i].p, s.w + items[i].w, s.mask | (((mask_data)1) << temp_bit));
          check_if_can_update (improv, -1, i);
          its_last[temp_bit] = t_it;
          d_last[temp_bit] = d_it;
        }
      }
    }
    if (improved)
      update_ranges_inc (true, true);
  }

  void subset_heuristic () {
    ll k = 0;
    while ((1LL << k) * 20 * k <= SZ (states))
      k++;

    vi left_cands, right_cands, sel_items;

    for (int idx = NEXT_R; idx < N; idx++)
      if (items[idx].dr)
        right_cands.push_back (idx);

    for (int idx = NEXT_L; idx >= 0; idx--)
      if (items[idx].dr)
        left_cands.push_back (idx);

    static mt19937 rng2 (0);
    shuffle (all (left_cands), rng2);
    shuffle (all (right_cands), rng2);

    int k30 = ceil (k * 0.3);
    vi rem_cands;
    FOR (i, SZ (left_cands))
      (i < k30 ? sel_items : rem_cands).push_back (left_cands[i]);
    FOR (i, SZ (right_cands))
      (i < k30 ? sel_items : rem_cands).push_back (right_cands[i]);

    if (SZ (sel_items) < k) {
      shuffle (all (rem_cands), rng2);
      for (int idx : rem_cands) {
        if (SZ (sel_items) >= k)
          break;
        sel_items.push_back (idx);
      }
    }

    k = SZ (sel_items);
    if (k == 0)
      return;

    mask_data total_subsets = ((mask_data)1) << k;

    for (mask_data mask = 3; mask < total_subsets; mask++) {
      if (__builtin_popcountll (mask) <= 1)
        continue;

      ll sum_p = 0;
      ll sum_w = 0;

      for (mask_data sub = mask; sub; sub &= sub - 1) {
        int bit = __builtin_ctzll (sub);
        int i = sel_items[bit];
        int sign = (i >= b ? 1 : -1);
        sum_p += sign * items[i].p;
        sum_w += sign * items[i].w;
      }

      auto it = upper_bound (states.begin (), states.end (), State (-1, W - sum_w, 0),
                             [] (const State &sa, const State &sb) { return sa.w < sb.w; });

      if (it == states.begin ())
        continue;
      it = prev (it);

      State &s = *it;

      if (s.p + sum_p > p_inc) {
        assert (s.w + sum_w <= W);

        auto save_its = its_last;
        auto save_d = d_last;
        auto st_mask = s.mask;

        int min_l = l, max_r = r;

        for (mask_data sub = mask; sub; sub &= sub - 1) {
          int bit = __builtin_ctzll (sub);
          int i = sel_items[bit];

          int pos = nextFreeBit (st_mask);

          d_last[pos] = i < b ? -1 : 1;
          its_last[pos] = items[i].id;
          min_l = min (min_l, i);
          max_r = max (max_r, i);

          st_mask |= ((mask_data)1) << pos;
        }

        State improv (s.p + sum_p, s.w + sum_w, st_mask);
        check_if_can_update (improv, min_l, max_r);

        its_last = save_its;
        d_last = save_d;
      }
    }
  }

  void two_optimal () {
    vi left_cands, right_cands;

    for (int idx = NEXT_R; idx < N; idx++)
      if (items[idx].dr)
        right_cands.push_back (idx);

    for (int idx = NEXT_L; idx >= 0; idx--)
      if (items[idx].dr)
        left_cands.push_back (idx);

    for (int l_idx : left_cands) {
      for (int r_idx : right_cands) {

        ll delta_p = items[r_idx].p - items[l_idx].p;
        ll delta_w = items[r_idx].w - items[l_idx].w;

        auto it = upper_bound (states.begin (), states.end (), State (-1, W - delta_w, 0),
                               [] (const State &sa, const State &sb) { return sa.w < sb.w; });

        if (it == states.begin ())
          continue;
        it = prev (it);

        State &s = *it;

        if (s.p + delta_p > p_inc && s.w + delta_w <= W) {

          auto save_its = its_last;
          auto save_d = d_last;
          auto st_mask = s.mask;

          int min_l = min (l, l_idx);
          int max_r = max (r, r_idx);

          // remove l
          int pos_l = nextFreeBit (st_mask);
          d_last[pos_l] = -1;
          its_last[pos_l] = items[l_idx].id;
          st_mask |= ((mask_data)1) << pos_l;

          // add r
          int pos_r = nextFreeBit (st_mask);
          d_last[pos_r] = 1;
          its_last[pos_r] = items[r_idx].id;
          st_mask |= ((mask_data)1) << pos_r;

          State improv (s.p + delta_p, s.w + delta_w, st_mask);

          check_if_can_update (improv, min_l, max_r);

          its_last = save_its;
          d_last = save_d;
        }
      }
    }
  }

  // Incumbent recovery and range navigation
  bool recover_solution () {
    cnt_rec++;
    if (last_inc != -1)
      assert (p_fix + p_inc == last_inc);
    else
      last_inc = p_fix + p_inc;
    if (is_reduced && !inc_was_reduced) {
      swap (items, sorted_items);
      is_reduced = false;
    }

    vi solution (SZ (original_items));
    FOR (i, b)
      solution[items[i].id] = items[i].d;

    FOR (h, SZMASK) {
      if ((((mask_data)1) << h) & mask_inc) {
        solution[its_inc[h]] += d_inc[h];
        assert (solution[its_inc[h]] >= 0);
      }
    }

    if (is_reduced) {
      undo_reduction (solution);
      is_reduced = false;
    }

    ll sol_w = 0, sol_p = 0;
    FOR (i, SZ (original_items)) {
      sol_w += solution[i] * original_items[i].w, sol_p += solution[i] * original_items[i].p;
      assert (solution[i] >= 0 && solution[i] <= original_items[i].d);
    }

    if (sol_p == p_inc && sol_w == w_inc) {
      ll wsum = 0;
      FOR (i, SZ (original_items)) {
        original_items[i].val += solution[i];
        wsum += solution[i] * original_items[i].w;
      }
      assert (wsum <= W);
      return true;
    } else {
      W = w_inc;
      FOR (i, N) {
        int id = items[i].id;
        if (i < b && i >= l_inc) {
          items[i].d = solution[id];
        } else {
          original_items[id].val += solution[id];
          if (i < l_inc || i > r_inc)
            items[i].d = 0;
          else
            items[i].d -= solution[id];
          p_fix += items[i].p * solution[id];
          w_fix += items[i].w * solution[id];
          W -= items[i].w * solution[id];
        }
        assert (items[i].d >= 0);
      }
#pragma omp simd
      FOR (i, N)
        if (items[i].d * items[i].w > W)
          items[i].d = W / items[i].w;

      ll wsum = 0;
      for (int i = 0; i < N && wsum <= W; i++)
        wsum += items[i].d * items[i].w;
      if (wsum <= W) {
        p_inc = 0;
#pragma omp simd reduction(+ : p_inc)
        FOR (i, N) {
          int id = items[i].id;
          int d = items[i].d;
          original_items[id].val += d;
          p_inc += (ll)d * items[i].p;
        }
        assert (p_fix + p_inc == last_inc);
        return true;
      }
      lb = last_inc - p_fix;
      return false;
    }
  }

  void expand_sort (int left, int right, int k, bool to_right) {
    while (left < right) {
      if (right - left < 10) {
        sort (items.begin () + left, items.begin () + right, [] (auto i1, auto i2) { return i1 < i2; });
        return;
      }

      uint32_t x = fast_rand32 ();
      uint32_t shift = ((x * (uint64_t)(right - left)) >> 32);
      int m = left + shift;

      swap (items[right - 1], items[m]);
      const Item pivot = items[right - 1];

      int lt = left, j = left, gt = right;
      while (j < gt) {
        if (items[j] < pivot) {
          swap (items[lt++], items[j++]);
        } else if (pivot < items[j]) {
          swap (items[j], items[--gt]);
        } else {
          j++;
        }
      }
      if (k < lt) {
        add_range (gt, right, to_right);
        right = lt;
      } else if (k >= gt) {
        add_range (left, lt, to_right);
        left = gt;
      } else {
        add_range (left, lt, to_right);
        add_range (gt, right, to_right);
        break;
      }
    }
  }

  inline int find_next_l (int i) {
    while (true) {

      for (; i >= 0; --i) {
        if (!items[i].dr)
          continue;

        if (DET (ps - lb - items[i].p, -(W - ws) - items[i].w, items[b].p, items[b].w) < 0) {
          decrease_max_bin (items[i].dr * items[i].w);
          items[i].dr = 0;
          continue;
        }

        break;
      }

      if (i < 0)
        return -1;

      while (!left_ranges.empty () && left_ranges.back ().l > i)
        left_ranges.pop_back ();

      if (!states.empty () && next_r == N) {
        if (states.back ().p - items[i].p <= p_inc) {
          decrease_max_bin (items[i].dr * items[i].w);
          items[i].dr = 0;
          continue;
        }
        if (states.back ().p - items[i].dr * items[i].p <= p_inc) {
          int new_d = (states.back ().p - p_inc - 1) / items[i].p;
          decrease_max_bin ((items[i].dr - new_d) * items[i].w);
          items[i].dr = new_d;
        }
      }

      if (left_ranges.empty ())
        return i;

      auto [left, right] = left_ranges.back ();
      if (right <= i || right - left <= 1)
        return i;
      left_ranges.pop_back ();

      for (int k = i; k >= left; --k) {
        auto &it = items[k];
        if (!it.dr || DET (ps - lb - it.p, -(W - ws) - it.w, items[b].p, items[b].w) < 0) {
          if (k != i) {
            it.dr = 0;
            swap (items[i], items[k]);
          }
          --i;
        }
      }

      if (i == left)
        return i;

      if (i >= left)
        expand_sort (left, i + 1, i, false);
    }
  }

  inline int find_next_r (int i) {
    while (true) {
      for (; i < N; ++i) {
        if (!items[i].dr || DET (ps - lb + items[i].p, -(W - ws) + items[i].w, items[b].p, items[b].w) < 0)
          continue;
        break;
      }

      if (i >= N)
        return N;
      while (!right_ranges.empty () && right_ranges.back ().r <= i)
        right_ranges.pop_back ();

      if (right_ranges.empty ())
        return i;

      auto [left, right] = right_ranges.back ();
      if (left > i || right - left <= 1)
        return i;
      right_ranges.pop_back ();

      for (int k = i; k < right; ++k) {
        auto &it = items[k];
        if (!it.dr || DET (ps - lb + it.p, -(W - ws) + it.w, items[b].p, items[b].w) < 0) {
          if (k != i) {
            it.dr = 0;
            swap (items[i], items[k]);
          }
          ++i;
        }
      }
      if (right - i <= 1)
        return i;

      if (i < right)
        expand_sort (i, right, i, true);
    }
  }
};

int main () {
  cin.tie (0)->sync_with_stdio (0);
  ll W;
  int n;
  cin >> n;
  cin.ignore ();

  Solver solver (n);
  ll sum_w = 0, sum_p = 0;

  FOR (i, n) {
    string line;
    getline (cin, line);
    istringstream iss (line);

    int id;
    ll p, w;
    int d = 1;

    iss >> id >> p >> w;
    iss >> d;

    solver.add_item (p, w, d);

    sum_w += w * d;
    sum_p += p * d;
  }

  cin >> W;

  clock_gettime (CLOCK_MONOTONIC, &t0);

  if (sum_w <= W) {
    cout << "OPT " << sum_p << " 0 " << fixed << setprecision (6) << give_time () << '\n';
    return 0;
  }

  ll ans = solver.Solve (W);

  cout << "OPT " << ans << " 0 " << fixed << setprecision (6) << give_time () << '\n';

  const bool print = false;
  if (print) {
    for (auto it : solver.items)
      cout << it.id << ' ' << it.p << ' ' << it.w << " x: " << it.val << '\n';
  }
}

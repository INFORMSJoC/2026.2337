# Benchmark instances

The instance files accompany the computational experiments in the RECORD paper.
The collection occupies approximately 3 GB and contains the three benchmark sets
below. The instance generators are not part of this archive.

| Directory | Contents |
| --- | --- |
| `knap_instances/` | 31,800 Pisinger-style 0-1 KP instances in 318 folders |
| `bounded_instances/` | 7,800 BKP instances in the 78 configured benchmark families, plus one additional instance |
| `jooken_instances/` | 3,240 hard KP instances, each with a `test.in` file and two accompanying `.out` files |
| `examples/` | Two small illustrative instances, with optimal profits 11 (KP) and 14 (BKP) |

## Pisinger-style benchmarks

KP folders are named `knapPI_<class>_<n>_<R>`, and BKP folders are named
`bknap_<class>_<n>_<R>`. Each folder contains `inst<number>.txt` inputs.

The families follow D. Pisinger (2005), *Where are the hard knapsack problems?*,
Computers & Operations Research 32(9), 2271–2284.
<https://doi.org/10.1016/j.cor.2004.03.002>.

The KP collection includes the locally generated extensions described in the
paper. The bounded instances adapt the Pisinger-style families to include item
multiplicities. The additional BKP instance is in `bknap_16_10000_1000/`; that
folder has no corresponding archived logs and is skipped during archived-result
analysis. Full RECORD runs also visit that folder.

## Jooken benchmark

Folders are named
`n_<n>_c_<capacity>_g_<groups>_f_<f>_eps_<eps>_s_<seed>`.
The runners use each folder's `test.in`. Accompanying `.out` files are retained
as supplied with the experimental material.

Reference: J. Jooken, P. Leyman, P. De Causmaecker (2022),
*A new class of hard problem instances for the 0–1 knapsack problem*,
European Journal of Operational Research 301(3), 841–854.
<https://doi.org/10.1016/j.ejor.2021.12.009>.

## Format and attribution

```text
n
id profit weight [multiplicity]
...
capacity
```

The fourth column specifies item multiplicity and defaults to 1 when absent.
The examples in `examples/` are repository-authored support material covered by
the root MIT license.

The literature benchmark files retain their original attribution and terms.
No separate dataset license file accompanied the imported benchmark collection;
the root MIT license does not relicense third-party data. Cite the relevant
benchmark paper above when reusing these instances.

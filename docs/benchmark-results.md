# dlsp-neumann-lab benchmark (T=256, d=16, 4 seeds unless noted)

## 1. Neumann-4 relative gradient error vs spectral radius (normal J, random g)
| rho | rel err W=4 | cosine | bound rho^4 | abs tail bound rho^4/(1-rho) |
|---|---|---|---|---|
| 0.3 | 0.0080 | 1.0000 | 0.0081 | 0.012 |
| 0.5 | 0.0620 | 0.9981 | 0.0625 | 0.125 |
| 0.7 | 0.2379 | 0.9713 | 0.2401 | 0.800 |
| 0.8 | 0.4057 | 0.9141 | 0.4096 | 2.048 |
| 0.9 | 0.6496 | 0.7604 | 0.6561 | 6.561 |
| 0.95 | 0.8067 | 0.5913 | 0.8145 | 16.290 |
| 0.99 | 0.9509 | 0.3110 | 0.9606 | 96.060 |
| 0.999 | 0.9814 | 0.1942 | 0.9960 | 996.006 |

## 2. Error vs number of Neumann terms W
| rho | W=1 | W=2 | W=3 | W=4 | W=6 | W=8 | W=12 | W=16 | W=32 |
|---|---|---|---|---|---|---|---|---|---|
| 0.7 | 0.6987 | 0.4878 | 0.3407 | 0.2379 | 0.1160 | 0.0566 | 0.0135 | 0.0032 | 0.0000 |
| 0.9 | 0.8980 | 0.8062 | 0.7237 | 0.6496 | 0.5234 | 0.4218 | 0.2742 | 0.1782 | 0.0317 |
| 0.99 | 0.9876 | 0.9753 | 0.9630 | 0.9509 | 0.9270 | 0.9037 | 0.8589 | 0.8166 | 0.6676 |

## 3. Horizon T at rho=0.9, W=4 (truncation vs finite horizon)
| T | rel err |
|---|---|
| 4 | 0.0000 |
| 8 | 0.3742 |
| 16 | 0.5348 |
| 64 | 0.6305 |
| 256 | 0.6496 |
| 1024 | 0.6545 |

## 4. Non-normality: same spectral radius, different norm (W=4)
| J | rho_spec | ||J|| | rel err | cosine |
|---|---|---|---|---|
| rotation rho=0.5 | 0.5 | 0.500 | 0.0620 | 0.9981 |
| diagonal rho=0.9 spread .5 | 0.9 | 0.900 | 0.3824 | 0.9239 |
| random ||J||=0.9 | - | 0.900 | 0.0719 | 0.9971 |
| shear rho=0.5 kappa=2 | 0.5 | 0.922 | 0.2223 | 0.9748 |
| shear rho=0.5 kappa=8 | 0.5 | 3.721 | 1.0000 | -0.0118 |
| jordan rho=0.5 super=0.5 | 0.5 | 0.995 | 0.7089 | 0.7053 |
| jordan rho=0.5 super=1 | 0.5 | 1.494 | 1.0000 | 0.0082 |
| jordan rho=0.9 super=1 | 0.9 | 1.891 | 1.0000 | 0.0135 |

## 5. Gradient alignment at rho=0.9, W=4 (J=rho*I worst-case geometry)
| g mode | rel err | cosine | abs tail / max||g|| |
|---|---|---|---|
| random | 0.6495 | 0.7606 | 1.487 |
| aligned | 0.6507 | 0.9948 | 6.561 |
| alternating | 0.6511 | 0.9571 | 0.656 |

## 6. Time-varying Jacobians J_t (W=4): effective decay is the product
| regime | mean ||J_t|| | rel err | cosine |
|---|---|---|---|
| constant rho=0.9 | 0.900 | 0.6522 | 0.7585 |
| rho_t ~ U[0.5,0.99] | 0.784 | 0.3210 | 0.9470 |
| rho_t ~ U[0.9,1.05] (some >1) | 0.987 | 0.8914 | 0.4536 |
| rho_t = 1.02 constant | 1.020 | 1.0000 | 0.0062 |

## 7. Picard prefill: iterations to 1e-6 relative state error (T=1024)
| rho | iters | speedup vs sequential (width=T) | speedup (width=64) |
|---|---|---|---|
| 0.5 | 19 | 53.9x | 3.37x |
| 0.7 | 38 | 26.9x | 1.68x |
| 0.9 | 131 | 7.8x | 0.49x |
| 0.95 | 269 | 3.8x | 0.24x |
| 0.99 | 1023 | 1.0x | 0.06x |
| 0.999 | 1023 | 1.0x | 0.06x |

## 8. Fixed-point bias when learning scalar decay (rho_true=0.9, T=128)
| noise | W | rho*_W | loss(rho*_W) | rho*_exact | min loss |
|---|---|---|---|---|---|
| 0.0 | 1 | 0.9000 | 0.0000 | 0.900 | 0.0000 |
| 0.0 | 2 | 0.9000 | 0.0000 | 0.900 | 0.0000 |
| 0.0 | 4 | 0.9000 | 0.0000 | 0.900 | 0.0000 |
| 0.0 | 8 | 0.9000 | 0.0000 | 0.900 | 0.0000 |
| 0.0 | 128 | 0.9000 | 0.0000 | 0.900 | 0.0000 |
| 0.5 | 1 | 0.9025 | 0.2803 | 0.900 | 0.2738 |
| 0.5 | 2 | 0.9016 | 0.2738 | 0.900 | 0.2738 |
| 0.5 | 4 | 0.8993 | 0.2738 | 0.900 | 0.2738 |
| 0.5 | 8 | 0.8975 | 0.2738 | 0.900 | 0.2738 |
| 0.5 | 128 | 0.8980 | 0.2738 | 0.900 | 0.2738 |
| 1.0 | 1 | 0.9049 | 1.1044 | 0.895 | 1.0931 |
| 1.0 | 2 | 0.9031 | 1.1044 | 0.895 | 1.0931 |
| 1.0 | 4 | 0.8987 | 1.0950 | 0.895 | 1.0931 |
| 1.0 | 8 | 0.8952 | 1.0931 | 0.895 | 1.0931 |
| 1.0 | 128 | 0.8960 | 1.0931 | 0.895 | 1.0931 |
| 2.0 | 1 | 0.9089 | 4.4198 | 0.890 | 4.3727 |
| 2.0 | 2 | 0.9059 | 4.3952 | 0.890 | 4.3727 |
| 2.0 | 4 | 0.8974 | 4.3731 | 0.890 | 4.3727 |
| 2.0 | 8 | 0.8903 | 4.3727 | 0.890 | 4.3727 |
| 2.0 | 128 | 0.8921 | 4.3727 | 0.890 | 4.3727 |

## 9. Value of carrying state (hidden AR(1) driver, T=20000)
| rho | MSE stateless | MSE state | ratio | MSE state, obs noise 0.5 |
|---|---|---|---|---|
| 0.3 | 1.095 | 0.998 | 1.10x | 1.022 |
| 0.5 | 1.328 | 0.998 | 1.33x | 1.063 |
| 0.7 | 1.948 | 0.998 | 1.95x | 1.124 |
| 0.9 | 5.133 | 0.998 | 5.15x | 1.206 |
| 0.99 | 48.560 | 0.998 | 48.68x | 1.250 |

## 10. Inverting the paper's headline numbers
- PPL -10.5%..-12.4% = 0.111..0.132 nats/token CE gain.
- Neumann-4 >2x faster/step than Reverse-BPTT: Amdahl implies the sequential backward fraction removed is > 50% of step time; 1.7-1.9x end-to-end implies 41%-47% of packed-run time.
- Picard prefill up to 20x: sequential fraction 95%; at T=1024 full width that needs <= 51 Picard iterations, i.e. (table 7) rho roughly <= 0.75 at tol 1e-6, or a looser tolerance / shorter prompt.
- 13% fewer FLOPs to match NoState loss while each step costs more: token-efficiency gain must exceed per-step overhead; if a step costs c x NoState, tokens needed fall to 0.87/c of NoState's (c=1.2 -> 0.725, c=1.5 -> 0.580).
- Neumann-4 matching exact validation loss is consistent (table 1) with an effective ||J|| around <=0.5 (rel err 6%, cosine 0.998) or with a larger truncation bias that gradient noise / loss insensitivity swamps: at ||J||=0.7 rel err is already 24% (cosine 0.971) and at 0.9 it is 65% (cosine 0.760), yet table 8 shows fixed-point loss can stay within ~0.2% of optimum even then.

(total 46.0s)

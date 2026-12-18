# dlsp-neumann-lab

Mô phỏng Python thuần cơ chế **Neumann-4 / Picard cho latent state truyền giữa token** trong bài *Deep Latent State Propagation for Autoregressive Transformers* ([arXiv:2612.23076](https://arxiv.org/abs/2612.23076), nộp 13/12/2026).

DLSP truyền một latent state liên tục từ gần đầu ra của token này tới gần đầu vào của token kế tiếp, song song với causal self-attention. Huấn luyện phải backprop qua chuỗi state đó: tác giả so solver backward song song **Neumann-4** (4 hạng) với **Reverse-BPTT** chính xác — Neumann-4 khớp validation loss, nhanh hơn 2×/step, dưới nửa peak memory — và dùng **Picard iteration** song song để tăng tốc prefill tới 20× khi suy luận. Mang state giảm perplexity 10,5–12,4% ở mô hình 35M/125M.

Repo này tuyến tính hoá chuyển trạng thái, `s_t = J·s_{t−1} + u_t`, để mọi thứ có oracle chính xác: adjoint Reverse-BPTT `λ_t = g_t + Jᵀλ_{t+1}`, adjoint Neumann W hạng `λ_t = Σ_{k<W} (Jᵀ)^k g_{t+k}`, Picard (Jacobi) cho prefill, và chặn hình học `ρ^W/(1−ρ)`. Câu hỏi trung tâm: cắt cụt ở W=4 vô hại khi nào, và vỡ khi nào — theo bán kính phổ/chuẩn toán tử của J, tính không chuẩn (non-normality), chân trời T, độ thẳng hàng của gradient, và Jacobian thay đổi theo thời gian.

## Kết quả chính (mô phỏng tổng hợp, T=256, d=16, 4 seed trừ khi ghi khác)

- **Sai số tương đối của Neumann-4 bám đúng ρ⁴:** ρ=0,3 → 0,008; 0,5 → 0,062; 0,7 → 0,238; 0,9 → 0,650; 0,99 → 0,951 (cosine 1,000 / 0,998 / 0,971 / 0,760 / 0,311). Với g ngẫu nhiên, sai số tương đối ≈ ρ^W gần như đẳng thức ở mọi W (ρ=0,9: W=8 còn 0,422, W=16 còn 0,178, W=32 còn 0,032; ρ=0,99: W=32 vẫn 0,668). Neumann-4 "khớp loss chính xác" do đó hàm ý hoặc ‖J‖ hiệu dụng ≲0,5, hoặc bias cắt cụt lớn hơn bị nhiễu gradient / độ không nhạy của loss nuốt mất (xem mục điểm cố định dưới).
- **Bán kính phổ không đủ — tính không chuẩn phá chặn:** Jordan ρ_spec=0,5, siêu đường chéo 1 (‖J‖=1,494) cho sai số tương đối 1,000, cosine 0,008 — gradient Neumann-4 gần như trực giao gradient thật dù bán kính phổ chỉ 0,5. Shear ρ=0,5, κ=8 (‖J‖=3,721) tương tự. Ngược lại ma trận ngẫu nhiên chuẩn hoá ‖J‖=0,9 chỉ sai 0,072 (cosine 0,997): phổ kỳ dị của ma trận ngẫu nhiên dốc, chỉ ít mode chạm 0,9. Đại lượng quyết định là phân phối giá trị kỳ dị của J, không phải ρ_spec hay ‖J‖ đơn lẻ.
- **Chân trời dài không cứu cắt cụt:** ρ=0,9, W=4: T=8 sai 0,374, T=64 sai 0,631, T=1024 sai 0,655 — bão hoà ở ρ⁴. T≤W thì chính xác tuyệt đối (assert trong test).
- **Thẳng hàng đổi sai số tuyệt đối, không đổi tương đối:** J=0,9I, g thẳng hàng mọi bước: đuôi tuyệt đối chạm đúng chặn 6,561·max‖g‖ (g ngẫu nhiên 1,487; g luân phiên dấu 0,656), nhưng sai số tương đối đều ~0,650 và cosine của g thẳng hàng lại cao nhất (0,995) — hướng gradient giữ tốt hơn độ lớn. Metric cosine lạc quan hơn metric độ lớn.
- **Jacobian thay đổi theo thời gian:** ρ_t ~ U[0,5;0,99] (trung bình 0,784) sai 0,321 — tốt hơn hẳn hằng số 0,9 (0,652) vì tích các Jacobian co theo trung bình hình học. Nhưng ρ_t ~ U[0,9;1,05] (trung bình 0,987, một phần >1) sai 0,891, và ρ_t=1,02 hằng số sai 1,000/cosine 0,006: chỉ cần state hơi giãn nở là Neumann-4 mất toàn bộ tín hiệu tầm xa.
- **Picard prefill bị chặn bởi ρ, không phải T:** T=1024, tol 1e-6: ρ=0,5 cần 19 vòng (53,9× nếu song song toàn chiều), 0,7 → 38 vòng (26,9×), 0,9 → 131 vòng (7,8×), 0,99 → 1023 vòng (1,0×, tức truyền tuần tự trá hình). Với chiều song song 64, ρ=0,9 đã chậm hơn tuần tự (0,49×). "Tới 20×" của bài báo hàm ý ρ hiệu dụng ≲0,75 ở tol này, hoặc tol lỏng/prompt ngắn hơn.
- **Bias điểm cố định nhỏ hơn bias gradient nhiều:** học hệ số suy giảm vô hướng ρ (thật 0,9) với nhiễu quan sát: không nhiễu thì mọi W cùng tối ưu chính xác (g=0 tại đó). Nhiễu σ=1: W=1 cố định tại ρ*=0,905, loss 1,104 so tối ưu 1,093 (+1,0%); W=4 tại 0,899, loss 1,095 (+0,2%); W=8 chạm tối ưu. Gradient sai 65% ở ρ=0,9 vẫn cho loss điểm cố định gần tối ưu — đây là cơ chế khiến Neumann-4 khớp validation loss được dù cắt cụt thô.
- **Giá trị của state:** driver ẩn AR(1): MSE stateless/state = 1,10× ở ρ=0,3, 1,95× ở 0,7, 5,15× ở 0,9, 48,7× ở 0,99; nhiễu quan sát state σ=0,5 cắt phần lớn lợi ích ở ρ cao (MSE 1,25 thay vì 1,00 ở ρ=0,99).
- **Đảo ngược số liệu bài báo:** PPL −10,5…−12,4% = 0,111–0,132 nat/token. Nhanh >2×/step hàm ý phần backward tuần tự bị loại bỏ >50% thời gian step (1,7–1,9× end-to-end → 41–47% thời gian packed run). Ít hơn 13% FLOPs để khớp loss NoState trong khi mỗi step đắt hơn c× hàm ý số token cần chỉ còn 0,87/c (c=1,2 → 0,725; c=1,5 → 0,580).

Số liệu đầy đủ: [docs/benchmark-results.md](docs/benchmark-results.md).

## Chạy

```bash
python3 -m unittest discover -s tests -v   # 22 test
python3 benchmarks/bench_dlsp_neumann.py   # 10 bảng, ~46 giây
```

Không cần thư viện ngoài.

## Giới hạn

- Tuyến tính hoá quanh quỹ đạo: Jacobian thật của DLSP thay đổi theo token và theo tham số đang học; bảng Jacobian theo thời gian chỉ chạm một phần của điều đó. Không huấn luyện mô hình ngôn ngữ, không tái lập số liệu bài báo.
- g (gradient theo state) ở đây là Gaussian đặt tay; gradient thật có cấu trúc tương quan với J và với dữ liệu, có thể thẳng hàng hơn (đuôi tuyệt đối lớn hơn) hoặc tự triệt tiêu.
- Mô hình chi phí Picard/Neumann là kế toán bước tuần tự, không phải wall-clock GPU thật; chi phí mỗi vòng Picard trên phần cứng thật còn phụ thuộc batch/prompt và băng thông bộ nhớ.

## English summary

Pure-Python simulation of the Neumann-4 / Picard latent-state solvers from Deep Latent State Propagation (arXiv:2612.23076). Linearising the state transition `s_t = J s_{t-1} + u_t` gives exact oracles: Reverse-BPTT adjoint, W-term Neumann adjoint, Picard prefill, and the geometric bound `rho^W/(1-rho)`. With random gradients the Neumann-4 relative error tracks `rho^4` almost exactly (0.062 at rho=0.5, 0.238 at 0.7, 0.650 at 0.9, 0.951 at 0.99), so matching exact validation loss implies either an effective `||J||` around 0.5 or a truncation bias that loss insensitivity swamps — learning a scalar decay shows W=4 fixed-point loss within ~0.2% of optimum despite a 65%-wrong gradient at rho=0.9. Spectral radius alone does not control the error: a Jordan block with rho_spec=0.5 gives relative error 1.000 (cosine 0.008), while a random matrix normalised to `||J||=0.9` errs only 0.072 — the singular-value distribution decides. Time-varying Jacobians help when their geometric-mean decay is small (U[0.5,0.99]: 0.321) and destroy the solver once some steps expand (U[0.9,1.05]: 0.891; constant 1.02: 1.000). Picard prefill iterations to 1e-6 at T=1024 grow from 19 (rho=0.5) to 131 (0.9) to 1023 (0.99), so the reported up-to-20x prefill speedup implies effective rho below ~0.75 at that tolerance. Inverting the headlines: -10.5..-12.4% PPL is 0.111-0.132 nats/token, and >2x per-step speedup implies the removed sequential backward was over half of step time.

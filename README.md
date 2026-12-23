# qaltmin-lab — Alternating minimization lập trình được: descriptor dùng chung mua được gì, và exactness vỡ ở đâu?

Lab mô phỏng chính xác (thư viện chuẩn Python, số học `Fraction`) lấy cảm hứng từ
Li, Xu, Shi & Zhang, *Programmable quantum alternating minimization circuits for
multiple learning objectives* (arXiv:2612.36330, nộp 22/12/2026). **Chỉ abstract
được đọc**: đây là mô hình cổ điển thu nhỏ, tường minh của lab — không phải mạch
lượng tử của tác giả; các số 36 gate cho loss thứ 9, giảm 83,7% gate, 9 bit thập
phân nhị phân giữ exact conditional update **không** được tái lập ở đây. Mọi con
số trong README đều do benchmark của repo này tính ra.

## Mô hình lab

- Hai khối tham số vô hướng `u, v`; mỗi objective trong "objective register" có
  dạng `f(u,v) = α(r − uv)² + βu² + γv²`. Descriptor của objective là bộ
  `(α, β, γ, r)`: mọi objective cùng họ dùng chung một template conditional
  update `u ← αrv/(αv² + β)`, `v ← αru/(αu² + γ)`, chỉ khác số trong descriptor.
- Objective register chọn objective theo từng vòng (schedule); trạng thái
  `(u, v)` mang qua các lần chọn. Số descriptor slot hữu hạn: objective va chạm
  slot bị tối ưu bằng descriptor của objective khác một cách im lặng.
- Độ chính xác hữu hạn `b` bit thập phân nhị phân (làm tròn sau mỗi update);
  workspace cleanup (uncomputation) mô hình hoá bằng residue cộng dồn làm trôi
  descriptor hiệu dụng nếu không dọn.
- Đếm gate theo mô hình đồ chơi được nêu rõ trong `core.py`: một vòng update
  trên ma trận 8×8 tốn 25 gate/phần tử, nạp một descriptor tốn 36 gate một lần
  (không phụ thuộc số vòng), chọn objective tốn 8 gate/vòng. Objective không
  tương thích (L1: `|r − uv| + λ(u² + v²)`, conditional update từng đoạn) bị ép
  qua template quadratic để đo giá của việc dùng chung sai họ.

## Phát hiện chính (số exact từ `benchmarks/bench.py`, 8 bảng, ~0,3 giây)

1. **Dùng chung thắng theo số objective, không theo số vòng.** Giảm gate so
   nhánh độc lập: 8 objective/4 vòng là 86,9%, 32 objective là 96,3%, nhưng
   tăng vòng 1→16 chỉ nhích 85,2%→87,3% ở 8 objective. Chi phí biên thêm
   objective thứ 9 trong slot cố định là 36 gate bất kể 1 hay 16 vòng, trong
   khi nhánh độc lập tốn 1.600→25.600 gate. Programmability mua ở chiều
   "nhiều objective", không mua ở chiều "nhiều vòng".
2. **Exact conditional update là ngoại lệ, không phải mặc định — và 9 bit
   không cứu được họ generic.** Census 112 conditional update/họ: β dyadic
   `1/2^k` chỉ exact ở một độ rộng nào đó tại **6/112** điểm; β mẫu lẻ
   `1/(2k+1)` cũng 6/112; β `k/10` là 2/144. Lý do cấu trúc: update exact với
   `b` bit ⟺ mẫu số rút gọn là lũy thừa của 2; mẫu số chứa thừa số lẻ > 1 thì
   **không độ rộng nào** exact, lỗi chỉ giảm ~2⁻ᵇ (β=1/3, v=1/2: update 12/7,
   lỗi b=2 là 3,6e-2, b=9 là 5,6e-4, b=12 là 7,0e-5). Khẳng định "9 bit đủ
   exact" của tác giả do đó phải dựa vào cấu trúc đặc biệt của họ rational
   penalty họ xét, không suy ra cho penalty hữu tỉ nói chung.
3. **Exact AM tự nó không biểu diễn được.** Bit-length mẫu số của `v` qua các
   vòng: 9, 42, 174, 701, 2.813, 11.260, 45.048 — nhân ~4 mỗi vòng vì mỗi
   conditional update bình phương mẫu số. Sau ~8 vòng số exact phình tới mức
   không tính nổi; độ chính xác hữu hạn không phải lựa chọn xấp xỉ mà là điều
   kiện để vòng lặp tồn tại. (Chính lab này sập vì chạy 200 vòng exact ở bản
   đầu — ghi lại thành phát hiện.)
4. **AM hội tụ về optimum toàn cục (β=γ, dạng đóng `p* = sign(r)·max(|r|−β,0)`)
   trừ điểm yên ngựa tại 0.** Khởi tạo `(0,0)` đứng yên tuyệt đối ở giá trị
   4,0 trong khi optimum 0,9375 (β=1/4, r=2); khởi tạo `(1,1)` chạm gap
   <1e-6 sau 11 vòng. Penalty yếu hội tụ chậm bất ngờ: β=1/64, r=4 sau 200
   vòng gap vẫn chưa xuống dưới 1e-6. Dấu đối xứng exact: `(−u,−v)` cho cùng
   giá trị.
5. **Lượng tử hoá không tạo chu trình trong census, nhưng tạo điểm dừng
   không dừng.** 108 cấu hình × 5 độ rộng: 108/108 về điểm cố định lượng tử,
   0 chu trình thật; nhưng 96/108 điểm cố định có gradient ≠ 0 — vòng lặp
   "hội tụ" vì lưới quá thô để di chuyển, không phải vì tới optimum. Gap trung
   bình tại điểm cố định giảm 0,155 (b=2) → 0,033 (b=3) → 8,4e-4 (b=6) →
   2,7e-5 (b=9).
6. **Thứ tự chọn objective quan trọng hơn tần suất.** 30 vòng: yếu-rồi-mạnh kết
   thúc ở giá trị objective yếu 15,50, mạnh-rồi-yếu là 0,467 — objective chọn
   cuối gần như quyết định điểm cuối, lịch sử trước bị ghi đè. Luân phiên
   yếu/mạnh mỗi vòng cho 14,67, gần như chỉ nghe objective mạnh; chu trình cả
   ba objective (kể cả target âm) kết thúc tệ ở cả ba (34,5 / 52,8 / 1,16).
   Register lập trình được không tự nó cho đa mục tiêu cân bằng.
7. **Va chạm descriptor slot là lỗi im lặng đắt.** 8 objective β từ 1 tới
   1/128: 1 slot làm 7/8 objective tệ hơn (gap trung bình 0,666 so chạy bằng
   descriptor riêng cùng số vòng), 2 slot 6/8 (0,374), 4 slot 3/8 (0,143),
   đủ 8 slot gap đúng 0. Không có tín hiệu lỗi nào trong vòng lặp — objective
   vẫn giảm đều, chỉ là của bài toán khác.
8. **Objective không tương thích: ép template đôi khi thắng cả exact.**
   L1 với λ=1/4, r=2: AM exact từng đoạn kẹt tại điểm kink bất đối xứng
   `(2,1)` giá trị 1,25, trong khi ép qua template quadratic đạt 1,125 trên
   chính objective L1 thật — conditional update exact không bảo đảm optimum
   chung tốt. Nhưng λ=1, r=4 ép template tệ hơn 3,0 (7,0 so 4,0). Dấu của
   hiệu ứng không cố định: 4/9 cấu hình ép thắng hoặc ngang, 5/9 thua.
9. **Không dọn workspace thì descriptor trôi và gap không tự lành.** Residue
   cộng 1/64 mỗi vòng: gap so optimum sau 5/10/20/40 vòng là
   0,0035 / 0,021 / 0,090 / 0,37, trong khi có cleanup gap giảm
   5,7e-4 → 1,2e-15. Lỗi uncomputation không bị vòng lặp hấp thụ — nó đổi
   bài toán đang giải.

## Chạy

```bash
python3 -m unittest discover -s tests   # 23 test
python3 -m benchmarks.bench             # 8 bảng, ~0,3 giây
```

## Giới hạn

Mô hình vô hướng hai khối, không có chồng chập/pha lượng tử, không có nhiễu
phần cứng; đếm gate là mô hình đồ chơi tự đặt (25/36/8) nên tỉ lệ phần trăm chỉ
so được trong mô hình, không đối chiếu số của tác giả. Residue workspace là
mô hình tuyến tính đặt tay. Census exactness phụ thuộc lưới `v` chọn; kết luận
cấu trúc (mẫu số lẻ ⇒ không exact ở mọi độ rộng) thì không phụ thuộc lưới.
Hướng v0.2: đọc toàn văn đối chiếu họ rational penalty và cách mã hoá descriptor
thật, khối vector/ma trận đầy đủ với descriptor theo hàng-cột, objective
register chồng chập (trộn descriptor theo trọng số), lịch chọn objective học
được thay vì cố định, residue ngẫu nhiên/pha.

## English summary

Exact small-model lab (stdlib Python, `Fraction` arithmetic) inspired by the
abstract of Li et al. (arXiv:2612.36330; abstract only — the authors' quantum
circuit and its 36-gate / 83.7% / 9-bit numbers are not reproduced). Two scalar
blocks, objectives `alpha(r-uv)^2 + beta u^2 + gamma v^2` selected from a
register, one shared descriptor-driven conditional-update template, finite
precision of b fractional bits, explicit workspace-residue model, and a stated
toy gate-counting model. Findings: sharing gains grow with objective count
(86.9% at 8 objectives/4 rounds, 96.3% at 32) but barely with rounds, and the
marginal 9th objective costs a flat 36 gates vs 1,600-25,600 independent;
exact conditional updates are the exception (6/112 census points for dyadic
beta, 6/112 for odd denominators, 2/144 for k/10 — an odd factor in the reduced
denominator makes exactness impossible at every width, so a 9-bit exactness
claim must rest on special structure of the chosen penalty family); exact AM
is itself unrepresentable, denominator bit-length quadrupling per round
(9, 42, 174, ..., 45,048 by round 7); AM reaches the closed-form global optimum
except at the exact zero saddle, and weak penalties converge very slowly;
quantised AM never cycles in the census (108/108 fixed points) but 96/108
fixed points are non-stationary, mean gap 0.155 at b=2 to 2.7e-5 at b=9;
objective-selection order dominates frequency (weak-then-strong ends at 15.50
on the weak objective vs 0.467 for strong-then-weak); descriptor-slot
collisions silently optimise the wrong objective (1 slot: 7/8 hurt, mean gap
0.666; enough slots: exactly 0); forcing an incompatible L1 objective through
the quadratic template sometimes beats exact L1 coordinate descent, which
stalls at an asymmetric kink (1.125 vs 1.25), and sometimes loses badly
(7.0 vs 4.0); skipping workspace cleanup drifts the descriptor and the gap
grows 0.0035 -> 0.37 over 40 rounds instead of vanishing.

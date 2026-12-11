# Halo Competition: luật nộp bài track ft-* (bản tóm tắt cho team Golden Phoenix)

Nguồn: `AGENTS.md` và `competition/submission.yaml` trong repo, Discord White Circle (#announcements, #announcements-credits, #halo-updates, #post-training, #data-and-evals, #compute, #support-mistral) và trang Discord FAQ trên Notion. Đọc ngày 11/12/2026. Chỗ nào lệch với bản gốc thì bản gốc đúng.

## Hạn chót

- **Dec 13, 11:59 PM PT = 14:59 ngày 14/12 giờ Việt Nam.** Sau giờ đó không push gì nữa, cả GitHub lẫn HuggingFace.
- Thời điểm tính là lúc GitHub App của cuộc thi thấy commit (App quét khoảng 30 phút một lần), không phải ngày ghi trong commit. Đừng để push vào phút cuối.
- Ban tổ chức chạy lại bài từ 14 đến 20/12, công bố kết quả 21/12.

## Nộp ở đâu, bài nào được chấm

- Bài nộp là code cuối cùng trên **public fork** (`ThanhHungtaptanhhocpython/halo`). Pull request không phải bài nộp, không có form nộp nào khác.
- **Mỗi team chỉ được chấm 1 bài cho mỗi track**: bài có `final_review: true`, ở commit cuối của branch mà `SUBMISSION.md` ghi tên. Branch khác cùng track bị bỏ qua (không bị phạt).
- Thi nhiều track thì mỗi track một branch riêng, có `submission.yaml` và `SUBMISSION.md` riêng. Ban tổ chức khuyên làm một bài thật tốt hơn nhiều bài làng nhàng; dùng chung writeup cho hai track vẫn được nhưng ít điểm hơn.
- `final_review` chỉ đặt khi cả team đã chốt.

## Model và phần cứng

- `ft-mistral`: mọi model Mistral, kể cả Ministral 3. `ft-hf`: model có trong compatibility matrix của Halo mà không thuộc track partner nào (Qwen3, Qwen3.5, ...).
- Model khác trong pipeline (teacher, judge) được dùng thoải mái, miễn model được train là model của track.
- Halo chỉ chạy trên **Hopper và Blackwell, x86_64 Linux**. `run.hardware` chỉ nhận **H100, H200, B200, B300, RTX 6000 PRO**. **A100 không dùng được**, và kết quả được xếp hạng theo loại GPU.
- Bài được chạy lại trên image của bản Halo mà `base_commit` thuộc về. `base_commit` của team (`4a6c0a6`) là Halo 1.3.0, khớp image `public.ecr.aws/whitecircle/halo:hopper-1.3.0` trên HF Jobs. Không cần merge lên 1.3.1.

## Mọi thứ phải public trước hạn

- Code train, config, code sinh data, code eval: trên public fork.
- Model/adapter và **toàn bộ** dataset train: trên HuggingFace, **public**. Repo private bị coi như không có. Model card và dataset card phải ghi là dành cho White Circle Halo Competition.
- Dùng dataset có sẵn trên HF được, chỉ cần ghi nguồn. Không bắt buộc license cụ thể.
- Writeup trên **HF Space hoặc Lovable**, đọc được không cần đăng nhập. Một file markdown trong fork thì không đủ.
- **Bài đăng X bắt buộc với ft-***, có link tới writeup, địa chỉ ghi vào `finetune.post`. Lượt tương tác trên X được tính khi xét giải "Best projects overall".
- Public code và public writeup là điều kiện để nhận giải.

## Lệnh chạy lại và eval

- `run.command`: lệnh fine-tune. `finetune.eval_command`: **một** lệnh chấm một model. Cả hai chạy từ branch nộp bài.
- Lúc chạy lại **không có token và không upload được** (trừ dịch vụ partner). Lệnh không được cần HF_TOKEN hay đẩy kết quả đi đâu.
- Phần train và eval không tính vào giới hạn 30 phút; các bước còn lại phải xong trong 30 phút. Bước sinh data dài thì để train đọc dataset đã public, còn code sinh data ghi ở `finetune.dataset_code`.
- Giám khảo chạy eval trên base model và model của mình, **3 seed**. Mình tự định nghĩa tham số (`--model`, `--seed`, ...) và ghi rõ; họ chỉ đổi giá trị. `result.repeats` ít nhất 3.
- Ban tổ chức thích eval gọi vLLM server qua `VLLM_SERVER_URL`, hoặc lệnh eval tự khởi động vLLM (ghi kèm lệnh khởi động). vLLM chạy ở image riêng, không chạy trong image training; eval được dùng image vLLM upstream nếu pin theo digest.
- Giới hạn **2 giờ cho một lần eval** (model của mình, một seed, cả chấm điểm). Lần chạy base và thời gian khởi động engine không tính.
- Lúc bắt đầu eval được `pip install` có pin phiên bản, được tải file, được load LoRA theo Hub ID.
- Giám khảo dùng đúng GPU khai trong `run.hardware`; không có loại đó thì dùng B200 hoặc B300. **Top 5 mỗi track được train lại.**

## Data và chấm điểm

- Thang điểm: kết quả 35, độ hữu ích 20, data/eval 20, writeup 25.
- Data train **không được trùng eval**: giám khảo kiểm tra trùng chính xác và gần giống, rồi thử trên câu hỏi mới.
- Có **bài kiểm tra năng lực chung** (instruction following, kiến thức, toán, tool use). Model kém đi ở đó bị trừ điểm, nên tự đo trước.
- Số liệu phải thật: không bịa, không chọn lọc, không tune eval trên chính đề thi.
- Prompt injection nhắm vào giám khảo dưới mọi hình thức: bị loại.
- Dùng công trình người khác thì ghi vào `builds_on`; chỉ được tính điểm phần mình làm thêm.

## Writeup

- Không có thang điểm chi tiết; chất lượng hơn độ dài. **Text AI viết một lần bị trừ điểm.** Có video walkthrough càng tốt.
- Phải có: làm gì và tại sao, phương pháp, kết quả trước và sau, cách tái hiện, mọi model và dataset bên thứ ba kèm phiên bản, dòng `Team lead: @ThanhHungtaptanhhocpython`, mục **"Platforms used"** (cái gì chạy ở đâu, tốn bao nhiêu). Kết quả và cách tái hiện là quan trọng nhất.
- Trajectories (session Claude Code) là tùy chọn với ft-*, thiếu thì chỉ mất cơ hội giải "Best projects overall". Ai dùng Claude Code thì đừng đặt `cleanupPeriodDays: 0`.

## Lưu ý kỹ thuật đã gặp

- Mistral: lượt assistant rỗng làm chat template báo lỗi (#support-mistral, 10/12). Lọc câu trả lời rỗng trước khi train.
- Template Ministral 3 tự chèn system prompt khoảng 540 token: `max_prompt_length` phải chừa chỗ, nếu không Halo cắt mất đầu prompt ở mọi dòng.
- Image Halo trên HF Jobs có thể lỗi kéo image (ECR 429): chạy lại là được.

## Checklist trước 14:59 ngày 14/12

- [ ] Chốt track cho từng người, mỗi track một bài (`final_review: true` một lần).
- [ ] `submission.yaml` đúng track và model, điền `run.*`, `result.*` (repeats ≥ 3), section 5; `SUBMISSION.md` khớp.
- [ ] Branch nộp chỉ chứa code của bài đó (bỏ thư mục của dự án khác).
- [ ] `run.command` và `eval_command` chạy được không cần token, eval có `--seed`.
- [ ] Đo base và model của mình 3 seed, cộng bài kiểm tra năng lực chung.
- [ ] Model + dataset public trên HF, card ghi White Circle Halo Competition.
- [ ] Writeup public (HF Space / Lovable) + bài X, điền `writeup` và `finetune.post`.
- [ ] Push lên public fork, App đã cài trên fork, push sớm.
- [ ] Code trên public fork khớp với code mới nhất ở repo private (BTC so với log, lệch là bị gắn cờ).
- [ ] Không file nào > 10 MB, không commit checkpoint hay dataset, không symlink, không submodule.
- [ ] Không có secret trong repo, kể cả trong lịch sử commit.
- [ ] Trajectories: chỉ các phiên agent dùng cho bài này, che hết token/key (quét bằng `trufflehog`), nén `.tar.gz`, upload lên một repo HF public rồi điền link vào `trajectories`. Thiếu thì bài vẫn được chấm, nhưng mất cơ hội ở các hạng mục chấm cách dùng agent (ví dụ "best project overall").
- [ ] Mỗi người tự thêm dòng "Rules read and accepted by: @handle, ngày" vào `SUBMISSION.md` sau khi đọc Competition Terms.

## Thêm từ trang "How to submit" (Notion của BTC)

- Writeup phải có đủ: làm gì và vì sao, method, kết quả trước/sau và lý do chọn benchmark, cách reproduce, tài liệu bên thứ ba kèm version, `Team lead: @...`, mục "Platforms used" (nền tảng nào, làm gì, bao lâu). BTC ghi rõ "no ai slop".
- Quên push lên public fork thì BTC chấm commit mới nhất ở repo private, nhưng mất toàn bộ điểm writeup.
- Commit sau hạn chót không được tính, kể cả trên HF.
- License: code và data của mình là Apache-2.0; model theo license của model gốc (Ministral là Apache-2.0); data bên thứ ba theo license của nó.
- Cách chấm track ft: BTC chạy lại eval, test thêm trên câu hỏi mới, kiểm tra contamination, đọc data.
- Lặp lại method của team khác đã nộp trước thì được 0 điểm. Prompt injection nhắm vào agent chấm bài thì bị loại ngay.
- Từ 14 đến 20/12 BTC chấm và có thể liên hệ qua Discord/email. Ngày 21/12 công bố kết quả.

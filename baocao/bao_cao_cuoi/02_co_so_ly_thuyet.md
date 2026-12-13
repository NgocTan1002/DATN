# CHƯƠNG 2 CƠ SỞ LÝ THUYẾT

Chương này trình bày các khái niệm và phương pháp làm nền cho đồ án: bài toán phát hiện tiếng nói giả mạo, các dạng tấn công, các bộ dữ liệu liên quan, đặc trưng LFCC và mạng LCNN của mô hình cơ sở, mô hình biểu diễn tự giám sát wav2vec 2.0 và XLS-R, các chiến lược dùng mô hình tiền huấn luyện, chỉ số đánh giá và vấn đề học đường tắt. Các thông số cài đặt cụ thể của đồ án được trình bày ở Chương 4.

## 2.1 Bài toán phát hiện tiếng nói giả mạo

### 2.1.1 Vị trí của bộ phát hiện giả mạo

Một hệ thống xác thực người nói tự động (ASV) nhận một đoạn tiếng nói cùng danh tính được khai báo và quyết định chấp nhận hay từ chối. Hệ thống ASV được thiết kế để phân biệt các người nói thật với nhau, nên có thể bị đánh lừa bởi tiếng nói giả mạo mang đặc điểm giọng của người được khai báo. Bộ phát hiện giả mạo (CM) được đặt trước hoặc song song với ASV để từ chối các đầu vào không phải tiếng nói thật do chính người nói tạo ra trực tiếp. Đồ án chỉ xét bộ CM độc lập, không xét bài toán kết hợp CM với ASV.

### 2.1.2 Phát biểu bài toán

Cho một đoạn tín hiệu tiếng nói $x$, bộ phát hiện giả mạo tính một điểm số $s(x) \in \mathbb{R}$. Trong đồ án, điểm cao hơn biểu thị bằng chứng giả mạo mạnh hơn. Nhãn dự đoán được xác định bằng một ngưỡng $\tau$:

$$
\hat{y}(x) = \begin{cases} 1 \ (\text{spoof}), & s(x) \ge \tau \\ 0 \ (\text{bonafide}), & s(x) < \tau \end{cases}
$$

Khi mô hình xuất ra logit $z$ cho lớp spoof, điểm số có thể dùng trực tiếp $z$ hoặc xác suất $\sigma(z) = 1/(1 + e^{-z})$; hai cách cho cùng thứ tự điểm nên cho cùng EER. Mô hình được huấn luyện bằng hàm mất mát entropy chéo nhị phân trên tập $\{(x_i, y_i)\}_{i=1}^{N}$:

$$
\mathcal{L}_{\text{BCE}} = -\frac{1}{N} \sum_{i=1}^{N} \left[ y_i \log \sigma(z_i) + (1 - y_i) \log \left(1 - \sigma(z_i)\right) \right]
$$

### 2.1.3 Kịch bản tấn công

Chuỗi thử thách ASVspoof chia tấn công thành hai kịch bản [@asvspoof2019]:

- **Truy cập logic (logical access, LA):** tiếng nói giả được đưa trực tiếp vào hệ thống dưới dạng tín hiệu số, ví dụ tiếng nói do TTS hoặc VC tạo ra rồi truyền qua kênh điện thoại hoặc ứng dụng.
- **Truy cập vật lý (physical access, PA):** tiếng nói được phát qua loa và thu lại bằng micro của hệ thống, điển hình là tấn công phát lại (replay).

## 2.2 Các dạng tấn công giả mạo

- **Tổng hợp tiếng nói từ văn bản (TTS):** sinh tiếng nói từ văn bản với giọng của người đích, thường gồm mô hình âm học sinh phổ và bộ mã hóa thanh âm (vocoder) sinh dạng sóng.
- **Chuyển đổi giọng nói (VC):** biến đổi tiếng nói của người nguồn sao cho mang đặc điểm giọng của người đích, giữ nguyên nội dung lời nói.
- **Nhiễu đối kháng (adversarial perturbation, AP):** thêm vào tín hiệu một nhiễu nhỏ được tối ưu có chủ đích để làm sai lệch quyết định của hệ thống nhận dạng hoặc xác thực, trong khi người nghe khó nhận ra khác biệt.
- **Phát lại (replay):** ghi lại tiếng nói thật của người đích rồi phát lại qua thiết bị. Tín hiệu mang dấu vết của loa, phòng và micro.

Bản phát hành VSASV mà đồ án sử dụng có ba nhóm giả mạo là VC, AP và replay [@vsasv]. Đồ án không phân loại riêng các nhóm này: chúng được gộp thành một lớp spoof khi huấn luyện, còn loại phát ngôn chỉ dùng để phân tích lỗi theo nhóm.

## 2.3 Các bộ dữ liệu liên quan

- **ASVspoof 2019** [@asvspoof2019]: bộ dữ liệu quy mô lớn dựa trên kho tiếng nói VCTK, gồm hai kịch bản LA và PA, có giao thức huấn luyện, phát triển và đánh giá cố định. Tập đánh giá chứa các thuật toán tấn công không xuất hiện khi huấn luyện, nhằm đo khả năng tổng quát hóa.
- **ASVspoof 2021** [@asvspoof2021]: bổ sung điều kiện kênh truyền, mã hóa nén (codec) và nhánh deepfake. Kết quả của thử thách cho thấy hiệu năng thường giảm mạnh khi điều kiện kiểm thử khác điều kiện huấn luyện.
- **VSASV** [@vsasv]: bộ dữ liệu tiếng Việt cho xác thực người nói có xét đến giả mạo, công bố tại Interspeech 2024. Bản công khai trên Hugging Face [@vsasv_hf] mà đồ án khảo sát có 220.963 bản ghi của 1.141 người nói, khác đáng kể so với số liệu trong bài báo (phân tích ở Chương 3).

<!-- nguồn: reports/vsasv_snapshot_verification.md (220.963 dòng, 1.141 speaker) -->

## 2.4 Đặc trưng LFCC

Hệ số cepstral theo thang tần số tuyến tính (LFCC) được tính tương tự hệ số cepstral theo thang Mel (MFCC), nhưng dùng dãy bộ lọc tam giác phân bố đều trên trục tần số tuyến tính thay vì theo thang Mel. Thang Mel dồn nhiều bộ lọc vào vùng tần số thấp để mô phỏng thính giác người, nên độ phân giải ở vùng tần số cao bị giảm. Với phát hiện giả mạo, vùng tần số cao lại thường chứa dấu vết của quá trình tổng hợp hoặc biến đổi tín hiệu; vì vậy LFCC cho kết quả tốt hơn MFCC trong nhiều thí nghiệm [@sahidullah2015] và được dùng trong các hệ thống cơ sở của ASVspoof 2019 [@asvspoof2019].

Quy trình tính LFCC cho một đoạn tín hiệu gồm các bước sau.

1. **Chia khung và lấy cửa sổ:** tín hiệu được chia thành các khung ngắn chồng lấp, mỗi khung nhân với cửa sổ Hann $w[n]$.
2. **Biến đổi Fourier thời gian ngắn (STFT):** với khung $t$ và chỉ số tần số $k$,
$$
X(t, k) = \sum_{n=0}^{L-1} x[tH + n] \, w[n] \, e^{-j 2\pi k n / K}
$$
trong đó $L$ là độ dài cửa sổ, $H$ là bước nhảy và $K$ là số điểm FFT. Phổ công suất là $P(t, k) = |X(t, k)|^2$.

3. **Dãy bộ lọc tuyến tính:** với $M$ bộ lọc tam giác $H_m(k)$ đặt cách đều trên dải tần, năng lượng dải lọc thứ $m$ là
$$
E(t, m) = \sum_{k} H_m(k) \, P(t, k), \quad m = 0, \dots, M-1
$$
4. **Thang logarit và biến đổi cosin rời rạc (DCT-II):** năng lượng được đưa về thang log, rồi biến đổi DCT-II chuẩn hóa trực giao để lấy $C$ hệ số đầu:
$$
c(t, n) = \alpha_n \sum_{m=0}^{M-1} \log E(t, m) \cos\left( \frac{\pi n (2m + 1)}{2M} \right), \quad n = 0, \dots, C-1
$$
trong đó $\alpha_0 = \sqrt{1/M}$ và $\alpha_n = \sqrt{2/M}$ với $n \ge 1$.

Kết quả là một ma trận đặc trưng kích thước $C \times T$ cho mỗi đoạn tiếng nói, với $T$ là số khung. DCT có tác dụng giải tương quan các năng lượng dải lọc và tập trung thông tin về hình dạng phổ vào các hệ số bậc thấp.

Trong cài đặt thực tế, bước đổi sang thang log thường kèm thao tác giới hạn dải động: các giá trị thấp hơn mức cực đại một khoảng cố định bị kẹp lại. Mức cực đại này phải được tính riêng cho từng đoạn tiếng nói; nếu tính chung trên cả lô dữ liệu, đặc trưng của một mẫu sẽ phụ thuộc vào các mẫu khác trong lô. Đồ án đã phát hiện và sửa đúng lỗi này (trình bày ở Chương 4 và Chương 5).

## 2.5 Mạng LCNN và cơ chế Max-Feature-Map

Mạng tích chập nhẹ (Light CNN, LCNN) [@lightcnn] là mạng tích chập dùng hàm kích hoạt Max-Feature-Map (MFM) thay cho ReLU. Với bản đồ đặc trưng đầu vào gồm $2C$ kênh $\{x_1, \dots, x_{2C}\}$, MFM chia thành hai nửa rồi lấy cực đại theo từng phần tử:

$$
y_k^{(i,j)} = \max\left( x_k^{(i,j)}, \, x_{k+C}^{(i,j)} \right), \quad k = 1, \dots, C
$$

trong đó $(i, j)$ là vị trí trên bản đồ đặc trưng. MFM vừa đóng vai trò hàm phi tuyến, vừa giảm một nửa số kênh, đồng thời hoạt động như một cơ chế chọn đặc trưng cạnh tranh: trong mỗi cặp kênh chỉ giá trị lớn hơn được truyền tiếp, nên mạng có xu hướng học các đặc trưng gọn và bền với nhiễu. Nhờ số tham số nhỏ, LCNN phù hợp với dữ liệu huấn luyện có quy mô vừa phải.

LCNN dùng đặc trưng LFCC hoặc phổ là một trong những hệ thống đơn mạnh nhất tại ASVspoof 2019 [@lavrentyeva2019] và trở thành mô hình cơ sở phổ biến cho bài toán chống giả mạo. Vì vậy đồ án chọn LFCC–LCNN làm mô hình cơ sở B0.

## 2.6 Học biểu diễn tự giám sát: wav2vec 2.0 và XLS-R

### 2.6.1 Học tự giám sát cho tiếng nói

Học tự giám sát (self-supervised learning, SSL) học biểu diễn từ dữ liệu chưa gán nhãn bằng một tác vụ phụ được xây dựng từ chính dữ liệu, ví dụ dự đoán phần tín hiệu bị che. Mô hình học được sau đó dùng làm bộ trích xuất đặc trưng cho tác vụ đích có ít dữ liệu gán nhãn. Với tiếng nói, cách tiếp cận này đặc biệt hữu ích vì dữ liệu chưa gán nhãn rất dồi dào, còn dữ liệu gán nhãn cho từng tác vụ (như giả mạo tiếng Việt) thì hạn chế.

### 2.6.2 Kiến trúc wav2vec 2.0

wav2vec 2.0 [@wav2vec2] học biểu diễn tiếng nói trực tiếp từ dạng sóng qua ba khối:

1. **Bộ mã hóa đặc trưng tích chập:** gồm 7 tầng tích chập một chiều, biến dạng sóng 16 kHz thành chuỗi vectơ ẩn $\mathbf{z}_1, \dots, \mathbf{z}_T$. Tổng bước nhảy của các tầng là 320 mẫu, nên mỗi vectơ ứng với khoảng 20 ms tín hiệu và có trường tiếp nhận khoảng 25 ms.
2. **Mạng ngữ cảnh Transformer:** các vectơ ẩn được chiếu tuyến tính, cộng mã hóa vị trí dạng tích chập, rồi đưa qua một chồng các tầng Transformer [@transformer] để tạo biểu diễn theo ngữ cảnh $\mathbf{c}_1, \dots, \mathbf{c}_T$. Mỗi tầng gồm cơ chế tự chú ý nhiều đầu và mạng truyền thẳng, có kết nối tắt và chuẩn hóa tầng.
3. **Mô-đun lượng tử hóa:** rời rạc hóa $\mathbf{z}_t$ thành $\mathbf{q}_t$ bằng các bảng mã học được (chọn bằng Gumbel-softmax), dùng làm mục tiêu cho tác vụ tiền huấn luyện.

Khi tiền huấn luyện, một tỷ lệ các vị trí trên chuỗi $\mathbf{z}$ bị che trước khi đưa vào Transformer. Tại mỗi vị trí bị che $t$, mô hình phải nhận ra mục tiêu lượng tử đúng $\mathbf{q}_t$ trong một tập ứng viên $\mathcal{Q}_t$ gồm $\mathbf{q}_t$ và các mẫu nhiễu lấy từ những vị trí khác. Hàm mất mát tương phản là

$$
\mathcal{L}_m = -\log \frac{\exp\left( \mathrm{sim}(\mathbf{c}_t, \mathbf{q}_t) / \kappa \right)}{\sum_{\tilde{\mathbf{q}} \in \mathcal{Q}_t} \exp\left( \mathrm{sim}(\mathbf{c}_t, \tilde{\mathbf{q}}) / \kappa \right)}
$$

trong đó $\mathrm{sim}(\mathbf{a}, \mathbf{b}) = \mathbf{a}^\top \mathbf{b} / (\|\mathbf{a}\| \|\mathbf{b}\|)$ là độ tương đồng cosin và $\kappa$ là tham số nhiệt độ. Hàm mất mát tổng cộng thêm một số hạng đa dạng $\mathcal{L}_d$ khuyến khích dùng đều các mục của bảng mã: $\mathcal{L} = \mathcal{L}_m + \alpha \mathcal{L}_d$.

### 2.6.3 XLS-R

XLS-R [@xlsr] áp dụng kiến trúc wav2vec 2.0 ở quy mô đa ngôn ngữ, tiền huấn luyện trên khoảng 436 nghìn giờ tiếng nói công khai thuộc 128 ngôn ngữ, với các phiên bản 300 triệu, 1 tỷ và 2 tỷ tham số. Phiên bản 300M dùng trong đồ án có 24 tầng Transformer với chiều ẩn 1.024. Do được tiền huấn luyện trên nhiều ngôn ngữ, XLS-R học được các đặc điểm âm học chung của tiếng nói không gắn với một ngôn ngữ cụ thể, nên phù hợp với tiếng Việt.

<!-- nguồn: configs/xlsr_pretrained_candidate.json (hidden_size 1024, num_hidden_layers 24). CẦN KIỂM: "436 nghìn giờ, 128 ngôn ngữ, 300M/1B/2B" đối chiếu bài báo XLS-R. -->

Các phân tích theo tầng của mô hình wav2vec 2.0 cho thấy các tầng khác nhau mã hóa các loại thông tin khác nhau: các tầng thấp gần với đặc điểm âm học của tín hiệu, các tầng giữa chứa nhiều thông tin ngữ âm, còn các tầng cuối chuyên biệt cho tác vụ tiền huấn luyện [@pasad2021]. Nhận xét này là cơ sở cho việc chỉ tinh chỉnh một số tầng cuối khi chuyển sang tác vụ mới.

### 2.6.4 Mô hình tự giám sát cho phát hiện giả mạo

Tak và cộng sự [@tak2022] dùng wav2vec 2.0 XLS-R làm phần đầu, tinh chỉnh cùng bộ phân loại và kết hợp tăng cường dữ liệu, đạt kết quả vượt trội trên ASVspoof 2021 so với các hệ thống dùng đặc trưng thủ công. Wang và Yamagishi [@wang2022ssl] so sánh nhiều mô hình tự giám sát làm phần đầu và cho thấy tinh chỉnh phần đầu cùng bộ phân loại giúp cải thiện rõ khả năng tổng quát hóa sang các tập đánh giá khác điều kiện. Các kết quả này cho thấy biểu diễn tự giám sát chứa thông tin hữu ích để phân biệt tiếng nói thật và giả, ngay cả khi mô hình chưa từng được tiền huấn luyện cho tác vụ này.

## 2.7 Gộp theo thời gian và bộ phân loại

Đầu ra của XLS-R là một chuỗi vectơ $\mathbf{h}_1, \dots, \mathbf{h}_T \in \mathbb{R}^D$ có độ dài thay đổi theo độ dài tín hiệu, trong khi bài toán cần một điểm số cho cả đoạn. Phép gộp thống kê (statistics pooling) [@snyder2018] tóm tắt chuỗi thành một vectơ cố định bằng cách ghép trung bình và độ lệch chuẩn theo thời gian:

$$
\boldsymbol{\mu} = \frac{1}{T} \sum_{t=1}^{T} \mathbf{h}_t, \qquad
\boldsymbol{\sigma} = \sqrt{ \frac{1}{T} \sum_{t=1}^{T} (\mathbf{h}_t - \boldsymbol{\mu})^2 + \varepsilon }, \qquad
\mathbf{u} = [\boldsymbol{\mu}; \boldsymbol{\sigma}] \in \mathbb{R}^{2D}
$$

trong đó phép bình phương và căn lấy theo từng phần tử, $\varepsilon$ là hằng số nhỏ chống chia cho 0. Trung bình phản ánh đặc điểm chung của đoạn, còn độ lệch chuẩn phản ánh mức biến thiên theo thời gian, vốn có thể khác nhau giữa tiếng nói thật và giả. Vectơ $\mathbf{u}$ được đưa qua một mạng truyền thẳng nhỏ để ra logit $z$ cho lớp spoof.

## 2.8 Chiến lược sử dụng mô hình tiền huấn luyện

Có ba cách phổ biến để dùng một mô hình tiền huấn luyện cho tác vụ đích:

- **Đóng băng (frozen):** giữ nguyên toàn bộ tham số của bộ mã hóa, chỉ huấn luyện phần gộp và bộ phân loại. Mô hình tiền huấn luyện đóng vai trò bộ trích xuất đặc trưng cố định. Chi phí bộ nhớ và thời gian thấp vì không cần tính và lưu gradient cho bộ mã hóa, nhưng biểu diễn không thích nghi được với tác vụ đích.
- **Tinh chỉnh từng phần (partial fine-tuning):** mở một số tầng Transformer cuối để cập nhật, giữ cố định các tầng còn lại. Cách này cho phép các tầng cuối, vốn chuyên biệt cho tác vụ tiền huấn luyện, thích nghi với tác vụ đích, trong khi các tầng thấp giữ được biểu diễn âm học chung. Số tham số cập nhật ít hơn nên giảm nguy cơ quá khớp khi dữ liệu huấn luyện nhỏ và giảm chi phí so với tinh chỉnh toàn bộ.
- **Tinh chỉnh toàn bộ (full fine-tuning):** cập nhật mọi tham số. Cách này linh hoạt nhất nhưng tốn bộ nhớ GPU nhất và dễ làm mất tri thức đã học khi dữ liệu đích ít.

Khi tinh chỉnh, phần tiền huấn luyện thường dùng tốc độ học nhỏ hơn nhiều so với bộ phân loại mới khởi tạo (tốc độ học phân biệt theo phần, discriminative learning rate [@howard2018]). Lý do là tham số tiền huấn luyện đã ở gần một nghiệm tốt và chỉ cần điều chỉnh nhẹ, còn bộ phân loại khởi tạo ngẫu nhiên cần bước cập nhật lớn hơn. Trong đồ án, X0 tương ứng chiến lược đóng băng, X1 tương ứng tinh chỉnh từng phần; số tầng mở và tốc độ học của bộ mã hóa được chọn trên tập phát triển (Chương 4).

## 2.9 Chỉ số đánh giá

### 2.9.1 Tỷ lệ báo nhầm, tỷ lệ bỏ sót và EER

Coi spoof là lớp dương. Với ngưỡng $\tau$, tỷ lệ báo nhầm (FPR, tiếng nói thật bị nhận là giả) và tỷ lệ bỏ sót (FNR, tiếng nói giả bị nhận là thật) là

$$
\mathrm{FPR}(\tau) = \frac{\left| \{ i : y_i = 0, \ s_i \ge \tau \} \right|}{\left| \{ i : y_i = 0 \} \right|}, \qquad
\mathrm{FNR}(\tau) = \frac{\left| \{ i : y_i = 1, \ s_i < \tau \} \right|}{\left| \{ i : y_i = 1 \} \right|}
$$

Khi tăng $\tau$, FPR giảm còn FNR tăng. Tỷ lệ lỗi bằng nhau (EER) là giá trị lỗi tại ngưỡng $\tau^*$ mà hai tỷ lệ bằng nhau:

$$
\mathrm{EER} = \mathrm{FPR}(\tau^*) = \mathrm{FNR}(\tau^*)
$$

Trên dữ liệu hữu hạn, hai đường FPR và FNR là hàm bậc thang nên thường không cắt nhau đúng tại một điểm dữ liệu; đồ án nội suy tuyến tính giữa hai điểm liền kề trên đường ROC, và xử lý các điểm số bằng nhau theo nhóm để kết quả không phụ thuộc thứ tự mẫu. EER càng thấp càng tốt. EER không phụ thuộc việc chọn ngưỡng trước và không bị ảnh hưởng bởi tỷ lệ giữa hai lớp, nên là chỉ số chính của bài toán chống giả mạo.

<!-- nguồn: src/metrics/eer.py (equal_error_rate: nội suy tuyến tính, xử lý điểm bằng nhau theo nhóm) -->

### 2.9.2 ROC-AUC

Đường ROC biểu diễn tỷ lệ phát hiện đúng $1 - \mathrm{FNR}(\tau)$ theo $\mathrm{FPR}(\tau)$ khi $\tau$ thay đổi. Diện tích dưới đường ROC (ROC-AUC) bằng xác suất một mẫu spoof chọn ngẫu nhiên có điểm cao hơn một mẫu bonafide chọn ngẫu nhiên:

$$
\mathrm{AUC} = \Pr\left( s(x^{+}) > s(x^{-}) \right)
$$

ROC-AUC càng gần 1 càng tốt. Chỉ số này đo khả năng xếp hạng trên toàn bộ dải ngưỡng, bổ sung cho EER vốn chỉ đo tại một điểm.

### 2.9.3 Macro-F1 và ngưỡng cố định

Với mỗi lớp $c$, F1 là trung bình điều hòa của độ chính xác (precision) và độ phủ (recall) tại một ngưỡng cố định; macro-F1 là trung bình cộng F1 của hai lớp, nên không bị lớp đông mẫu chi phối. Khác với EER, macro-F1, FPR và FNR phụ thuộc ngưỡng. Trong thực tế hệ thống phải dùng một ngưỡng chọn trước, nên đồ án lấy ngưỡng tại điểm EER trên tập phát triển rồi giữ cố định ngưỡng này khi chấm tập kiểm thử và khi chạy chương trình minh họa. Chênh lệch giữa FPR và FNR trên tập kiểm thử tại ngưỡng này cho biết ngưỡng chọn trên dev có còn cân bằng khi dữ liệu thay đổi hay không.

### 2.9.4 Khoảng tin cậy bootstrap theo người nói

Các mẫu của cùng một người nói có đặc điểm giọng, thiết bị và môi trường ghi giống nhau nên không độc lập với nhau. Nếu lấy mẫu lại theo từng phát ngôn, khoảng tin cậy sẽ hẹp hơn thực tế. Vì vậy đồ án dùng bootstrap theo cụm người nói [@efron1993]: gọi $\mathcal{S}$ là tập người nói trong tập đánh giá; ở lần lặp $b = 1, \dots, B$, lấy mẫu có hoàn lại $|\mathcal{S}|$ người nói từ $\mathcal{S}$, gộp toàn bộ phát ngôn của các người nói được chọn và tính lại EER thành $\mathrm{EER}^{*}_{b}$. Khoảng tin cậy 95% là khoảng phân vị

$$
\mathrm{CI}_{95\%} = \left[ Q_{0{,}025}\left( \{ \mathrm{EER}^{*}_{b} \} \right), \ Q_{0{,}975}\left( \{ \mathrm{EER}^{*}_{b} \} \right) \right]
$$

Để so sánh hai hệ thống $A$ và $B$ trên cùng tập đánh giá, đồ án dùng bootstrap ghép cặp: ở mỗi lần lặp $b$, cùng một tập người nói lấy mẫu lại được dùng để tính EER của cả hai hệ thống, và lấy hiệu $\Delta^{*}_{b} = \mathrm{EER}^{*}_{A,b} - \mathrm{EER}^{*}_{B,b}$. Nếu khoảng phân vị 95% của $\{\Delta^{*}_{b}\}$ không chứa 0, chênh lệch giữa hai hệ thống được coi là vượt mức dao động do tập người nói đánh giá. Cần lưu ý khoảng tin cậy này chỉ đo dao động theo người nói đánh giá; dao động do hạt giống huấn luyện được đo riêng bằng độ lệch chuẩn qua ba hạt giống.

<!-- nguồn: src/metrics/bootstrap.py (speaker_bootstrap, paired_speaker_bootstrap: lấy mẫu lại cụm speaker có hoàn lại, CI percentile) -->

## 2.10 Học đường tắt và kiểm tra tính hợp lệ

### 2.10.1 Khái niệm

Học đường tắt (shortcut learning) [@geirhos2020] là hiện tượng mô hình đạt kết quả tốt trên tập đánh giá cùng phân bố nhờ dựa vào các đặc điểm dễ học nhưng chỉ tình cờ gắn với nhãn trong dữ liệu, thay vì đặc điểm bản chất của tác vụ. Mô hình như vậy có tỷ lệ lỗi thấp trên tập kiểm thử nhưng thất bại khi đặc điểm tình cờ đó không còn, ví dụ khi dữ liệu đến từ nguồn khác.

Với phát hiện tiếng nói giả mạo, đường tắt dễ xuất hiện vì tiếng nói thật và tiếng nói giả thường được tạo bằng các quy trình khác nhau. Müller và cộng sự [@muller2021] chỉ ra rằng trên ASVspoof 2019 LA, độ dài khoảng lặng ở đầu và cuối phát ngôn tương quan mạnh với nhãn; mô hình chỉ dựa vào khoảng lặng đã đạt EER thấp, và khi cắt bỏ khoảng lặng thì hiệu năng của nhiều hệ thống giảm rõ. Các đặc điểm khác có thể trở thành đường tắt gồm:

- **Tần số lấy mẫu gốc và dấu vết lấy mẫu lại:** nếu một nhóm dữ liệu được tạo ở tần số lấy mẫu khác rồi chuyển về 16 kHz, bộ lọc chống chồng phổ có thể để lại dấu vết ở dải tần cao gắn với nhóm đó.
- **Biên độ và mức âm lượng:** nếu tiếng nói giả được chuẩn hóa biên độ khác tiếng nói thật.
- **Khoảng lặng và nhiễu nền:** độ dài khoảng lặng, mức nhiễu nền hoặc đặc điểm kênh ghi khác nhau giữa các nhóm.
- **Danh tính người nói hoặc nội dung lời nói:** nếu cùng người nói hoặc cùng câu xuất hiện ở cả tập huấn luyện và tập đánh giá.

### 2.10.2 Các phép kiểm tra

Đường tắt không thể loại trừ hoàn toàn, nhưng có thể đo mức phụ thuộc bằng các phép kiểm tra sau, được đồ án sử dụng:

- **Kiểm tra rò rỉ:** bảo đảm không có người nói hoặc nội dung trùng giữa các tập (Chương 3).
- **Phân tích thống kê theo nhóm:** so sánh phân bố các đặc điểm nghi ngờ (năng lượng dải cao, biên độ, khoảng lặng) giữa bonafide và từng loại tấn công.
- **Can thiệp lúc chấm:** biến đổi tín hiệu kiểm thử để xóa đặc điểm nghi ngờ (ví dụ lọc thông thấp để bỏ dải tần cao, cắt khoảng lặng hai đầu, thêm nhiễu nền) rồi đo thay đổi của EER, tỷ lệ bỏ sót và tỷ lệ báo nhầm. Nếu EER tăng mạnh, mô hình phụ thuộc đáng kể vào đặc điểm đó.
- **Huấn luyện lại không có đặc điểm nghi ngờ:** huấn luyện mô hình trên dữ liệu đã xóa đặc điểm đó (ví dụ âm thanh đã lọc thông thấp) và so sánh EER với mô hình gốc. Nếu EER gần tương đương, mô hình gốc ít có khả năng chỉ dựa vào đặc điểm này.
- **Thử ngoài phân bố:** chấm mô hình trên dữ liệu thu từ nguồn khác để quan sát định tính khả năng tổng quát hóa.

Kết quả của một phép can thiệp cần được diễn giải thận trọng: phép biến đổi tín hiệu có thể xóa cả thông tin hữu ích lẫn đặc điểm đường tắt, nên EER tăng chưa chắc chỉ do đường tắt, và EER không đổi cũng không chứng minh mô hình không có đường tắt khác. Vì vậy đồ án dùng kết hợp nhiều phép kiểm tra và ghi rõ giới hạn diễn giải của từng phép (Chương 5).

## 2.11 Kết luận chương

Chương này đã trình bày bài toán phát hiện tiếng nói giả mạo dưới dạng phân loại nhị phân dựa trên điểm số và ngưỡng, các dạng tấn công và bộ dữ liệu liên quan. Hai hướng tiếp cận được đồ án so sánh là đặc trưng thủ công LFCC kết hợp LCNN, và biểu diễn tự giám sát XLS-R với hai chiến lược đóng băng và tinh chỉnh từng phần. EER là chỉ số chính, đi kèm ROC-AUC, macro-F1 tại ngưỡng cố định chọn trên dev và khoảng tin cậy bootstrap theo người nói. Cuối cùng, nguy cơ học đường tắt và các phép kiểm tra tương ứng là cơ sở để diễn giải đúng các kết quả EER thấp ở Chương 5. Chương tiếp theo trình bày dữ liệu và giao thức thực nghiệm.

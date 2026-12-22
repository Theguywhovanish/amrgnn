# Pipeline kết hợp genome và mạng gene suy ra từ STRING

## Mục tiêu và trạng thái

Mỗi chủng K. pneumoniae có một mẫu thuộc tính gene, nhưng dùng chung tập nút gene và mạng cạnh STRING. Kết hợp biểu diễn này với nhánh genomic hiện tại bằng embedding theo isolate_id.

Repo đã triển khai các stage trong `src/gene_string/`, cấu hình tại `conf/gene_string/kpn.json`. Đây là mô tả kiến trúc và hợp đồng dữ liệu, không phải kết quả huấn luyện mới. Theo `experiments/gene_string/REPORT.md`, audit có 1.667 genome, 32.313 bản ghi nguồn, 20 kháng sinh. Pilot annotation chọn 12 genome nhưng chưa thành công. STRING chưa tải được và các thí nghiệm A/B/C/D chưa có kết quả.

## Sơ đồ pipeline

```mermaid
flowchart TD
    DNA["1.667 genome assemblies: nucleotide FASTA .fna"]
    DNA --> ANN["Annotation CDS và dịch mã: Prokka"]
    ANN --> FAA["Protein amino acid: annotation.faa"]
    ANN --> GFF["CDS coordinates và gene/protein IDs: annotation.gff, cds_mapping.tsv"]
    DNA --> AB["ABRicate: nucleotide so với nucleotide; AMR database và VFDB"]
    DNA --> AM["AMRFinderPlus: nucleotide + protein + GFF, --plus"]
    FAA --> AM
    GFF --> AM
    AM --> CALL["Chuẩn hóa bằng chứng thành gene_calls.tsv và gene_evidence.tsv"]
    AB --> CALL
    GFF --> CALL
    CALL --> PRES["gene_presence.tsv: N chủng x G gene, giá trị 0/1 hoặc NA"]
    CALL --> MAP["Gene canonical ↔ protein của chủng ↔ STRING protein"]
    FAA --> MAP
    GFF --> MAP
    STR["STRING cùng version/organism: aliases, info, sequences, links"] --> MAP
    MAP --> PROJ["Chiếu cạnh protein sang các gene canonical"]
    STR --> PROJ
    PROJ --> AG["nodes.tsv, edges.tsv: mạng gene chung G x G"]
    AG --> GGNN["Gene GNN dùng chung trọng số; pooling riêng từng chủng"]
    PRES --> GGNN
    DNA --> GEN["Unitig features + SNP và FCGR isolate graphs"]
    GEN --> OLD["Hai nhánh genomic GCN"]
    OLD --> FUSE["Ghép embeddings cùng isolate_id"]
    GGNN --> FUSE
    FUSE --> HEAD["MLP dự đoán mục tiêu kháng sinh"]
    Y["MIC đo thực tế hoặc nhãn AST đã xác minh"] --> TRAIN["Loss và đánh giá trên split chung"]
    HEAD --> TRAIN
```

## Bước nào dùng nucleotide và amino acid?

| Bước | Query | Reference | Kết quả |
|---|---|---|---|
| Annotation | Genome nucleotide | Mô hình dự đoán CDS và database annotation | CDS, tọa độ và protein dịch mã |
| ABRicate | Contig nucleotide | Database nucleotide AMR/độc lực | Hit theo tọa độ, identity và coverage |
| AMRFinderPlus | Protein và/hoặc nucleotide; GFF nối tọa độ | Database protein/nucleotide và protein HMM | Gene/nhóm gene, phương pháp phát hiện, biến thể được hỗ trợ |
| Mapping STRING bằng accession | Accession được xác minh | STRING aliases/crosswalk | Quan hệ định danh, không phải căn chỉnh trình tự |
| Mapping STRING khi không có accession | Protein amino acid của chủng | Protein amino acid trong STRING | BLASTP/DIAMOND protein homology và các ứng viên |
| SNP/FCGR | Genome nucleotide hoặc vùng gene nucleotide | Reference genome/vị trí vùng gene | Độ tương đồng giữa các chủng |

ABRicate không tự xuất ra một bộ protein đã dịch mã. Muốn lấy protein tương ứng với một hit nucleotide, phải nối tọa độ hit với CDS annotation, sau đó lấy trình tự từ `.faa`. Không dịch toàn bộ contig trong một reading frame tùy ý. AMRFinderPlus cũng chủ yếu xuất bảng bằng chứng; protein FASTA bắt nguồn từ annotation.

## Input/output và định dạng file

Các đường dẫn dưới đây mô tả tên artifact của extension. Một file chưa tồn tại khi stage tạo ra nó chưa thành công.

| File | Format và nội dung | Vai trò |
|---|---|---|
| `raw_data/<isolate_id>.fna` | FASTA nucleotide; `>contig_id` rồi trình tự A/C/G/T/... | Genome gốc của mỗi chủng |
| `annotation/annotation.faa` | FASTA amino acid; `>local_protein_id` rồi trình tự protein | Query protein để đối chiếu STRING |
| `annotation/annotation.gff` | GFF3: seqid, source, type, start, end, score, strand, phase, attributes | Nối gene/CDS/protein với tọa độ genome |
| `cds_mapping.tsv` | TSV: local_gene_id, local_protein_id, contig, start, end, strand và Dbxref nếu có | Crosswalk nội bộ của mỗi chủng |
| `amrfinder.tsv` | TSV nguyên bản của AMRFinderPlus | Lưu gene hit, accession, phương pháp và chất lượng |
| `abricate_DATABASE.tsv` | TSV: SEQUENCE, START, END, STRAND, GENE, %COVERAGE, %IDENTITY, DATABASE, ACCESSION... | Lưu hit nucleotide; giữ riêng từng database |
| `gene_evidence.tsv` | TSV chuẩn hóa, một dòng cho mỗi quan sát của công cụ | Giữ bằng chứng và truy xuất nguồn |
| `gene_calls.tsv` | TSV có isolate_id, local_gene_id, local_protein_id, canonical_gene_id, category, identity, coverage, status, call_type... | Hợp nhất các hit trùng và xử lý xung đột |
| `*.protein.aliases.*.txt.gz` | Bảng nén ánh xạ STRING protein ID với alias và nguồn alias | Tìm accession tương ứng; phải đọc header của version thực tế |
| `*.protein.info.*.txt.gz` | TSV nén, protein ID và annotation/name | Metadata của protein STRING |
| `*.protein.sequences.*.fa.gz` | FASTA amino acid nén, header chứa STRING ID | Reference cho protein alignment |
| `*.protein.links.*.txt.gz` | Bảng phân tách whitespace: protein1, protein2, combined_score | Mạng liên hệ chức năng protein |
| `protein_string_mapping.tsv` | TSV mapping và bằng chứng; giữ các ứng viên mơ hồ | Nối protein của chủng với STRING ID |
| `nodes.tsv`, `node_order.tsv` | Gene canonical và chỉ số nút cố định | Định nghĩa G nút dùng chung |
| `edges.tsv` | TSV gene endpoints/chỉ số và confidence weight | Danh sách cạnh gene dùng chung |
| `gene_presence.tsv` | Ma trận TSV: isolate_id rồi G cột gene | N hàng chủng, G cột thuộc tính có/không |
| `labels.tsv`, `split.json` | TSV nhãn và JSON phân chia isolate IDs | Mục tiêu học và split thống nhất giữa mô hình |

`*.gz` chỉ là nén. Không được đọc file links như CSV có dấu phẩy. Tên cột output gốc có thể thay đổi theo version; parser và raw output cần cùng được lưu.

## Chuyển mạng protein thành mạng gene

1. Chọn một STRING reference KPN và một version duy nhất. Cấu hình hiện tại chọn MGH78578, organism `272620`, version `12.0`; cần xác minh lại metadata của file tải về. Không dùng species ID `573` như thể đó là STRING reference proteome ID.
2. Tạo canonical_gene_id theo accession/family hoặc crosswalk đã kiểm tra. Không gộp tùy ý bằng gene symbol vì synonym, allele và paralog có thể gây nhầm.
3. Nối canonical gene với CDS/protein của chủng. Với accession bên ngoài đáng tin cậy, thử đối chiếu aliases trước. Prokka local IDs không tự động là STRING IDs.
4. Nếu thiếu mapping định danh, align amino acid với STRING protein sequences. Cấu hình hiện tại yêu cầu identity, query coverage và target coverage tối thiểu 90%. Đây là ngưỡng thiết kế cần đánh giá, không chứng minh orthology hay chức năng giống hệt.
5. Giữ mapping mơ hồ để kiểm tra. Không tự chọn một paralog khi có nhiều ứng viên đạt ngưỡng. Gene không map được vẫn có thể giữ làm nút cô lập.
6. Với cạnh STRING `(protein_A, protein_B)`, tra hai đầu mút sang `(canonical_gene_A, canonical_gene_B)` rồi tạo cạnh gene khi mapping đủ rõ.
7. Cấu hình hiện tại lọc combined_score >=700, weight=score/1000, loại self-loop và gộp cạnh trùng theo score tối đa. Số 700 là ngưỡng confidence lựa chọn, không phải xác suất tương tác 70%.

Mạng STRING mặc định biểu diễn **functional association**. Cạnh suy ra không tự chứng minh protein gắn trực tiếp, gene điều hòa gene kia, hoặc tương tác thật sự hoạt động trong từng chủng. Có thể chọn file physical links cho câu hỏi về tương tác vật lý, nhưng vẫn phải phân biệt bằng chứng và suy luận.

## Mạng chung, thuộc tính khác theo chủng

Gọi N=1.667 và G là số gene canonical sau chuẩn hóa, chưa biết trước G khi annotation/mapping chưa chạy xong.

- `A_gene`: G x G, dùng chung cho tất cả chủng.
- `P`: N x G, mỗi hàng là một chủng.
- `x_i = P[i, :].reshape(G, 1)`: thuộc tính đầu vào của gene graph cho chủng i.
- `P[i,g]=1`: có bằng chứng đạt tiêu chí phát hiện gene g trong chủng i.
- `P[i,g]=0`: pipeline xử lý thành công nhưng không có phát hiện đạt tiêu chí. Đây là operational non-detection, không đảm bảo gene vắng mặt sinh học.
- `P[i,g]=NA`: chủng chưa xử lý hoặc dữ liệu lỗi. Không đổi NA thành 0.

Ví dụ minh họa, không phải kết quả đo:

| isolate_id | gene_A | gene_B | gene_C |
|---|---:|---:|---:|
| KPN_1 | 1 | 0 | 1 |
| KPN_2 | 0 | 1 | 1 |

Hai hàng dùng cùng node order và cùng A_gene. Không nhân bản 1.667 ma trận cạnh trong lưu trữ. Trong batch, tính GNN riêng theo chiều chủng để không trộn gene features giữa các chủng.

Presence không biểu diễn mức biểu hiện, copy number, tính toàn vẹn protein hay đột biến kháng thuốc. Đột biến điểm cần một nhóm đặc trưng riêng. Nếu chỉ giữ AMR/virulence genes, đồ thị cảm sinh có thể thưa; cần báo cáo mapping rate, số gene cô lập và số thành phần liên thông. Không thêm hàng xóm STRING rồi tự gán presence=1.

## Ghép với mô hình genomic hiện tại

Nhánh hiện tại: nút là isolate, hai adjacency SNP/FCGR có kích thước N x N. Nhánh mới: nút là gene, adjacency STRING có kích thước G x G. Không cộng hoặc ghép trực tiếp hai loại adjacency.

Mỗi nhánh trả một embedding cho từng chủng:

```text
z_genomic[i] = genomic_GCN(unitig_features, A_SNP, A_FCGR)[i]
z_gene[i]    = pool(gene_GNN(x_i, A_gene))
z_combined[i]= concat(z_genomic[i], z_gene[i])
prediction[i] = MLP(z_combined[i])
```

Module `src/gene_string/models.py` đã có `SharedGeneGNN`, `ExistingGenomicEncoder` và `CombinedModel`. Adapter lấy hidden embeddings của hai genomic branches trước prediction head cũ. Nhánh gene dùng learned canonical-node embeddings được điều kiện hóa bởi presence, hai weighted graph layers và mean pooling.

Đánh giá A/B/C/D trên cùng cohort, nhãn và split: A genomic-only, B gene-GNN-only, C combined, D mô hình tuyến tính trên gene presence. C chỉ được xem là cải thiện khi so với các đối chứng tương ứng trên cùng protocol.

**Khác biệt mục tiêu cần giữ rõ:** cấu hình extension hiện tại dự đoán Actual MIC trên log2 scale có xử lý censoring và split 70/15/15. Kết quả lịch sử trong slide là phân loại AST từ Predicted MIC với 10 repeated 80/10/10 splits. Không so sánh trực tiếp hai bộ điểm. Muốn tiếp tục phân loại S/R phải xác minh nhãn/breakpoint, thêm classification head/loss và đánh giá lại tất cả đối chứng cùng protocol.

## Các việc cần hoàn tất trước khi có kết quả

Thiết lập Linux tools và database snapshots, tải STRING organism-scoped, kiểm tra đơn vị/nguồn Actual MIC và vocabulary unitig không rò rỉ nhãn. Chạy pilot thật 12 chủng, kiểm tra chất lượng annotation/mapping/mạng rồi mới mở rộng toàn cohort. Các yêu cầu cụ thể và nguyên nhân từng stage bị chặn nằm trong `experiments/gene_string/REPORT.md`.

### Lần tiếp tục trong Docker ngày 2026-10-24

- Container riêng: `amrgnn-protein-pilot`, mount repository tại `/work`.
- Cấu hình riêng: `conf/gene_string/kpn_linux_pilot.json`; output riêng `experiments/gene_string_linux_pilot/`.
- Đã tải và xác thực các file STRING organism 272620, version 12.0.
- Audit Linux hoàn tất đủ 1.667 genome và không phát hiện FASTA lỗi.
- Prokka 1.14.6, AMRFinderPlus 3.12.8, ABRicate 1.0.1 và DIAMOND 2.1.10 đã cài. `environment-explicit.txt` lưu các package cụ thể.
- AMRFinder database ghim `2024-07-22.1`, là bản tương thích với công cụ đã cài, không phải bản mới nhất. ABRicate packaged snapshots ncbi/vfdb có ngày index `2025-Jan-14`; index date không bảo đảm mọi record cập nhật tới ngày đó.
- Pilot đặt `annotation.prokka_noanno=true`: Prokka vẫn dự đoán CDS và dịch mã nhưng bỏ tìm chức năng protein tổng quát. AMRFinderPlus/ABRicate cung cấp chức năng AMR/độc lực, mapping STRING dùng protein alignment khi không có accession tin cậy. Config mặc định cũ không thay đổi.
- Người dùng chưa biết đơn vị và nguồn Actual MIC. Trạng thái provenance giữ false; không chạy supervised MIC training hoặc báo cáo hiệu năng mới.

Theo dõi trạng thái thực tế mới nhất trong `experiments/gene_string_linux_pilot/REPORT.md` và logs. Không suy ra pilot đã thành công chỉ từ việc cài xong môi trường.

### Pilot mở rộng toàn proteome

`scripts/build_string_context_pilot.py` tái sử dụng các annotation đã xác thực của 12 chủng, tạo một thí nghiệm riêng tại `experiments/gene_string_context_pilot/`. Mạng AMR/virulence-only cũ giữ nguyên.

Kết quả thực tế: 60.652 protein, gộp trình tự trùng còn 22.632 query. Có 49.750 protein map rõ theo identity và hai coverage >=90%, 135 protein map mơ hồ, 10.767 chưa map. Bộ nút tham chiếu cố định có 4.776 STRING protein/gene-locus IDs và 33.685 cạnh không hướng ở score >=700. Trong đó 4.368 nút có ít nhất một phát hiện rõ trong pilot; mạng cảm sinh trên các nút đó có 30.016 cạnh, thành phần lớn nhất 3.660 nút và 552 nút cô lập.

Đây là mạng theo gene-locus tham chiếu suy ra từ protein homology, không phải danh sách ortholog đã xác minh cho mọi chủng. Ma trận presence có 1.667 x 4.776 ô đặc trưng nhưng mới 12 hàng được xử lý; 1.655 hàng còn lại là NA. Candidate target của protein map mơ hồ là NA, trừ khi protein khác map rõ và hỗ trợ presence=1. Nhãn gene AMR/độc lực, kể cả allele không map được, giữ trong `amr_virulence_presence.tsv` riêng.

Mạng nhiều cạnh hơn chưa chứng minh mô hình dự đoán tốt hơn. Chưa chạy huấn luyện R/S hay MIC mới. Số liệu, checksum và bảng theo từng chủng nằm trong `REPORT.md`, `graph_qc.json`, `isolate_qc.tsv`, `input_manifest.json` và `complete.json` của thí nghiệm mới.

## Tài liệu chính thức

- AMRFinderPlus input nucleotide/protein/GFF: https://github.com/ncbi/amr/wiki/Running-AMRFinderPlus
- ABRicate dùng nucleotide databases và các cột output: https://github.com/tseemann/abricate
- STRING aliases và semantics của interaction: https://string-db.org/help/faq/
- STRING organism files và protein sequences: https://string-db.org/cgi/download.pl
- Chi tiết implementation tại repo: `docs/gene_string.md`.

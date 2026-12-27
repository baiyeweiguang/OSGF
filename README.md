# OSGF

**Observation-Space Galerkin Flow** 是面向大规模光束法平差（Bundle Adjustment，BA）的 CPU 求解器。本仓库将 [Observation-Space-Geometry](https://github.com/baiyeweiguang/Observation-Space-Geometry/tree/3f6128d28ea779d1936158e6699c977be6a2df14) 中的 OSGF 优化版整理为独立 C++20 工程，提供单目 BAL 和标定双目两个入口、Ceres 对照程序、图像前端和独立误差检查器。

[快速开始](#快速开始) · [性能对照](#性能对照) · [从图像到轨迹](#从图像到轨迹) · [复现实验](#复现实验) · [完整 CSV](results/comparison.csv)

**12 个 BAL 问题**的共同误差达标加速几何平均为 **6.88×**，按各自第八步时间计算为 **3.81×**。六个留出问题的达标加速几何平均为 **4.42×**。Final 1936 的末步 RMSE 略高于 Ceres。**六组 SfM** 的后端达标加速几何平均为 **5.64×**，计入前端后的估算仅为 1.026–1.032×。这些结果受所选问题、迭代预算和 Ceres 配置影响。

## 快速开始

需要支持 OpenMP 的 C++20 编译器、Eigen 3.4、CMake 3.20 或更高版本。对照程序另需 Ceres 2.2。Python 工具使用 Python 3.11 或更高版本。在仓库根目录执行以下命令，非系统依赖可通过 `CMAKE_PREFIX_PATH` 指向本地安装。

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
export OMP_NUM_THREADS=2 OMP_THREAD_LIMIT=2 OMP_DYNAMIC=FALSE
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DOSGF_CERES=ON \
  -DPython3_EXECUTABLE="$PWD/.venv/bin/python"
cmake --build build -j 2
ctest --test-dir build -j 1 --output-on-failure
python tools/fetch_bal.py data/bal 93-61203
python bench/run.py runs/example data/bal/93-61203
python solve.py bal data/bal/93-61203/graph.bin --threads 2 --out runs/estimate.bin
```

只编译求解器可去掉 `-DOSGF_CERES=ON` 并设置 `-DBUILD_TESTING=OFF`。Apple Clang 需要提供 libomp 的头文件和动态库路径，示例见[构建与数据格式](docs/format.md)。`solve.py` 支持 `--target-sse`，未命中目标时退出码为 2。请使用新的输出目录，脚本会拒绝覆盖已有实验。

### 算法与实现

- [共享控制器](src/control.hpp) 根据模型预测与真实重投影下降量的偏差选择下一步校正方式，保留真实代价检查和回溯。
- [单目 BA](src/bal/join.cpp) 默认从按轨迹计算的隐式 Schur 乘积开始，白化相机块并复用低曲率方向。根据上一步线性迭代数和图结构估算显式组装的收益与内存。可用 `--assembly auto|implicit|track|row` 进行消融。
- [双目 BA](src/stereo/motion.cpp) 使用相邻位姿的相对坐标、重叠窗口预条件和冻结矩阵校正，利用连续观测轨迹加速点回代。标定和首帧固定。任意非连续可见性图请使用单目入口或先拆分连续轨迹。
- 两端均使用双精度和平方损失。控制器不读取场景名称、参考轨迹或跑分表。

## 性能对照

**O / C** 按 OSGF 优化版、Ceres 排列。所有数据均为 Apple Silicon 上的单轮实测，每个求解器最多两个 CPU 线程，串行运行。开发组和留出组来自此前的优化实验，图像实验使用独立工程重新建图和求解。各组运行时间不同，毫秒级差异尤其容易受到调度影响。

- **达标时间**。从同一张图和相同初值出发，取两端独立复算的末步 SSE 较大者乘以 `1.00000001` 作为事后共同门槛。按各自真实误差检查点取首次命中的累计墙钟时间，不插值。加速倍数为 Ceres 达标秒数除以 OSGF 达标秒数，使用未舍入值。
- **末步时间和误差**。列出各自最后一次迭代检查点时间和 `sqrt(SSE / 观测数)`。求解时间含求解器初始化，不含图像前端、文件解析、末次导出和外部验证。双目 OSGF 沿用原程序边界，初始代价计算在计时前，Ceres 计入问题构建和初始求值。两者停止规则不同，达标倍数不能解释为完全收敛的加速倍数。
- **复核**。[检查器](bench/verify.py) 从导出的相机和点重建末步 SSE，核对旋转、固定根位姿和双目正深度。中间检查点取程序日志。旧实验 CSV 保留当时的目标列和其他方法，README 和[统一对照表](results/comparison.csv)由[报告脚本](tools/report.py)按上述两方口径重算。

### BAL 开发组

[BAL 原始数据](https://grail.cs.washington.edu/projects/bal/)使用完整 pre 观测，误差单位为像素。两方各 8 次外层尝试，优化 9 参数相机和 3D 点，固定同一根相机的 6 维外参。Ceres 使用解析导数、`ITERATIVE_SCHUR`、`SCHUR_JACOBI`，内迭代上限 50，η 为 0.1。OSGF 使用默认 `auto` 和宽度 8。

<!-- bal -->
| 数据 | 观测数 | 目标 RMSE | 达标秒 O / C | 加速 | 末步秒 O / C | 末步 RMSE O / C |
|---|---:|---:|---:|---:|---:|---:|
| Final 93 | 287,451 | 1.006310 | 0.1920 / 1.5140 | 7.88× | 0.2505 / 1.5140 | 1.006310 / 1.006310 |
| Final 4585 | 9,125,125 | 1.068623 | 6.6578 / 76.0547 | 11.42× | 12.6684 / 76.0547 | 1.062866 / 1.068623 |
| Ladybug 1197 | 563,734 | 1.114011 | 0.3292 / 2.0045 | 6.09× | 0.6674 / 2.0045 | 1.067048 / 1.114011 |
| Dubrovnik 356 | 1,255,268 | 0.891108 | 1.4112 / 11.5163 | 8.16× | 2.8741 / 11.5163 | 0.886085 / 0.891108 |
| Venice 427 | 1,699,145 | 1.124569 | 1.4007 / 10.3524 | 7.39× | 1.7679 / 10.3524 | 1.120808 / 1.124569 |
| Venice 1778 | 5,001,946 | 0.986578 | 0.4466 / 20.3407 | 45.54× | 3.9048 / 23.4117 | 0.823359 / 0.986578 |
<!-- /bal -->

Venice 1778 上 Ceres 有多次试探被拒，OSGF 第一步就达到了共同目标。该图的达标倍数对目标选择尤其敏感。[原始检查点](results/development/trace.csv)

### BAL 留出组

这六个问题在优化结束后才测试。部分问题与开发组来自同一场景，存在大量相同的二维观测，不能视为六个完全独立的新场景。见[观测重合检查](results/holdout/overlap.csv)和[运行顺序](results/holdout/order.txt)。

<!-- holdout -->
| 数据 | 观测数 | 目标 RMSE | 达标秒 O / C | 加速 | 末步秒 O / C | 末步 RMSE O / C |
|---|---:|---:|---:|---:|---:|---:|
| Trafalgar 257 | 225,911 | 0.931115 | 0.4840 / 1.7385 | 3.59× | 0.5847 / 1.9280 | 0.929701 / 0.931115 |
| Ladybug 1723 | 678,718 | 1.105938 | 0.7222 / 2.8330 | 3.92× | 1.3262 / 2.8330 | 1.057497 / 1.105938 |
| Dubrovnik 308 | 1,045,197 | 0.866368 | 1.6908 / 11.9973 | 7.10× | 4.2292 / 11.9973 | 0.863417 / 0.866368 |
| Final 3068 | 1,653,812 | 1.465570 | 1.1221 / 6.7038 | 5.97× | 3.3736 / 9.7670 | 1.404731 / 1.465570 |
| Venice 951 | 3,748,892 | 0.945375 | 5.0041 / 13.3973 | 2.68× | 6.4294 / 14.4174 | 0.933340 / 0.945375 |
| Final 1936 | 5,213,733 | 1.335694 | 9.0610 / 42.0749 | 4.64× | 9.0610 / 42.0749 | 1.335694 / 1.335678 |
<!-- /holdout -->

### 双目固定图

每条观测含归一化的左目横纵坐标和右目横坐标。下表 RMSE 是三个通道合成的归一化误差，不能与 BAL 像素数值横比。Ceres 使用 `SPARSE_SCHUR` 和 Eigen Sparse，初始信赖域半径为 1e8，最多 6 次尝试。OSGF 使用宽度 8、停止估计阈值 1e-6。KITTI 02 是 4,661 帧的既有图，合成图使用固定随机种子和 10,000 帧。

<!-- stereo -->
| 数据 | 观测数 | 目标 RMSE | 达标秒 O / C | 加速 | 末步秒 O / C | 末步 RMSE O / C |
|---|---:|---:|---:|---:|---:|---:|
| KITTI 02 | 5,238,794 | 0.000941916 | 0.1327 / 18.0503 | 136.00× | 0.2813 / 18.0503 | 0.000940828 / 0.000941916 |
| 合成双目 10k | 6,596,700 | 0.000901838 | 0.3342 / 15.7417 | 47.10× | 0.3342 / 18.0910 | 0.000901838 / 0.000901838 |
<!-- /stereo -->

KITTI 02 的共同目标在 OSGF 第一步命中。若采用开发时预先锁定的更严目标 SSE ≤ 4.63715703，OSGF 在第 2 步用时 0.219 秒，Ceres 在第 6 步仍未达到该目标。合成图的短连续轨迹也不代表所有双目图。

## 从图像到轨迹

两个前端只在建图时使用图像、标定和指定的传感器数据。每张图生成一次，两端共享完全相同的初值、观测和固定约束。参考位姿只在两端求解结束后由[评估脚本](bench/trajectory.py)读取。**含前端比值**为 `(前端秒 + Ceres 末步秒) / (前端秒 + OSGF 末步秒)`，是分项求和估计，不含通用图转换、跨进程开销、导出和评估。

### Strecha SfM

[增量 SfM](frontend/sfm.py)读取 [openMVG 收录的 Strecha 图像](https://github.com/openMVG/SfM_quality_evaluation)，使用半分辨率 RootSIFT、近邻图像匹配、几何过滤、两视图初始化、PnP 和三角化。使用每张图的标定内参归一化后映射到焦距 1380 的虚拟相机，BA 仍优化焦距与两项径向畸变。第一张表的单位是虚拟像素。第二张表为相机中心经 Sim(3) 对齐后的 RMSE 除以参考相机中心最大间距，以百分比给出。

<!-- sfm -->
| 数据 | 观测数 | 目标 RMSE | 达标秒 O / C | 加速 | 末步秒 O / C | 末步 RMSE O / C |
|---|---:|---:|---:|---:|---:|---:|
| Herz-Jesus-P25 | 43,994 | 0.425557 | 0.0308 / 0.2094 | 6.81× | 0.0530 / 0.2094 | 0.425557 / 0.425557 |
| Herz-Jesus-P8 | 14,934 | 0.396220 | 0.0118 / 0.0584 | 4.94× | 0.0139 / 0.0633 | 0.396220 / 0.396220 |
| castle-P19 | 25,675 | 0.397537 | 0.0233 / 0.1610 | 6.92× | 0.0309 / 0.1610 | 0.397535 / 0.397537 |
| castle-P30 | 52,406 | 0.418106 | 0.0407 / 0.2924 | 7.18× | 0.0659 / 0.2924 | 0.418088 / 0.418106 |
| entry-P10 | 20,554 | 0.364254 | 0.0144 / 0.0710 | 4.92× | 0.0220 / 0.0795 | 0.364254 / 0.364254 |
| fountain-P11 | 26,677 | 0.325112 | 0.0197 / 0.0774 | 3.92× | 0.0372 / 0.1054 | 0.325112 / 0.325112 |

| 数据 | 使用帧 / 总帧 | 有参考帧 | 三维点 | 前端秒 | 初值 % | OSGF % | Ceres % | 含前端比值 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Herz-Jesus-P25 | 25 / 25 | 25 | 13,825 | 5.685 | 0.097205 | 0.057165 | 0.057158 | 1.0273× |
| Herz-Jesus-P8 | 8 / 8 | 8 | 4,856 | 1.556 | 0.160257 | 0.029028 | 0.029028 | 1.0314× |
| castle-P19 | 19 / 19 | 19 | 9,162 | 4.495 | 0.213178 | 0.617758 | 0.617633 | 1.0287× |
| castle-P30 | 30 / 30 | 30 | 15,972 | 6.994 | 0.347416 | 0.497556 | 0.501022 | 1.0321× |
| entry-P10 | 10 / 10 | 10 | 6,220 | 2.218 | 0.163198 | 0.116905 | 0.116909 | 1.0257× |
| fountain-P11 | 11 / 11 | 11 | 7,779 | 2.302 | 0.055503 | 0.022065 | 0.022065 | 1.0292× |
<!-- /sfm -->

六组共注册 103 / 103 台相机。两端均降低了六组重投影误差。两组 Castle 的相机中心误差反而上升，说明仅凭重投影下降无法推断绝对几何精度的改善。

### EuRoC MAV

[双目前端](frontend/euroc.py)处理 [EuRoC MAV](https://projects.asl.ethz.ch/datasets/euroc-mav/) 的 V1_01_easy 全序列。两次都进行立体校正、直方图均衡、角点检测、前后向 LK 检查、双目三角化和 PnP。vo 为纯双目，gyro 用相邻帧间的陀螺仪角速度积分初始化时间方向的光流。两张图分别做离线全局视觉 BA。没有使用加速度计、偏置状态或 IMU 预积分残差，因此这里没有评测完整紧耦合 VIO。

第一张表沿用双目归一化误差。第二张表为左相机中心的 ATE RMSE，单位米。由机体参考姿态和左目外参得到参考相机中心，按图像时间戳插值，仅评估参考覆盖区间。对齐使用 SE(3)，不拟合尺度。每种跟踪方式各自生成观测，跨行的重投影代价不属于同一个目标函数。

<!-- euroc -->
| 数据 | 观测数 | 目标 RMSE | 达标秒 O / C | 加速 | 末步秒 O / C | 末步 RMSE O / C |
|---|---:|---:|---:|---:|---:|---:|
| V1_01_easy-gyro | 1,623,967 | 0.001148883 | 0.0847 / 5.8104 | 68.59× | 0.1129 / 5.8104 | 0.001148808 / 0.001148883 |
| V1_01_easy-vo | 1,623,582 | 0.001146312 | 0.1055 / 5.5425 | 52.55× | 0.1450 / 5.5425 | 0.001146246 / 0.001146312 |

| 数据 | 使用帧 / 总帧 | 有参考帧 | 三维点 | 前端秒 | 初值 m | OSGF m | Ceres m | 含前端比值 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| V1_01_easy-gyro | 2912 / 2912 | 2871 | 130,259 | 43.097 | 0.173902 | 0.065384 | 0.068557 | 1.1319× |
| V1_01_easy-vo | 2912 / 2912 | 2871 | 130,511 | 34.981 | 0.178476 | 0.067410 | 0.070673 | 1.1537× |
<!-- /euroc -->

两次 Ceres 的前两次尝试都没有降低 SSE。OSGF 在第 2 步达到共同门槛，末步 ATE 比 Ceres 低约 3 毫米。计入前端后，纯双目和陀螺仪辅助两行的估算加速分别为 1.15× 和 1.13×。一次飞行、两种跟踪方式无法说明其他飞行序列的精度或实时性。

## 复现实验

以下命令接续快速开始中的环境设置。数据和构建产物留在本地。各数据集的使用和再分发遵循原作者条款。

### BAL 和双目图

`fetch_bal.py` 根据[开发清单](results/development/inputs.csv)和[留出清单](results/holdout/inputs.jsonl)校验压缩文件 SHA-256。下载全部 12 个问题需使用新的目录。只需某几张图时，用空格分隔的问题编号替换 `all`。

```sh
python tools/fetch_bal.py data/all-bal all
python bench/run.py runs/bal data/all-bal/*
mkdir -p data/stereo
python tools/stereo_graph.py data/stereo/graph.bin
python bench/run.py runs/synthetic data/stereo
```

[KITTI Odometry](https://www.cvlibs.net/datasets/kitti/eval_odometry.php) 使用 Geiger、Lenz 和 Urtasun 等人的灰度双目和标定数据。将原始归档分别放在 `data/gray.zip` 和 `data/calib.zip`，保留内部目录结构。已有原版 `data/02/graph.bin` 时只执行最后一行。固定图 SHA-256 为 `de21a2434e04d243889ee3eca72b67402d12d29bd8d525ae2acb8ef7fd9234c4`。重新提取时，OpenCV 版本等差异可能改变图。

```sh
mkdir -p data/02
echo 02 > data/02/seq
ln -s ../gray.zip data/02/gray.zip
ln -s ../calib.zip data/02/calib.zip
python frontend/kitti/frontend.py data/02
python frontend/kitti/motion.py data/02 2
python frontend/kitti/link.py data/02
python bench/run.py runs/kitti data/02
```

### Strecha 和 EuRoC

本次使用 [openMVG 归档版本](https://github.com/openMVG/SfM_quality_evaluation/tree/348a981ef51112e9848acfb20004f4ed6fbc6ce3)和 [EuRoC 的公开镜像](https://huggingface.co/datasets/pepijn223/euroc-mirror/tree/main)，EuRoC 原始数据由 [ETH Zürich](https://www.research-collection.ethz.ch/items/bcaf173e-5dac-484b-bc37-faf97a594f1f) 发布。以下脚本直接读取 ZIP。图像实验使用 Python 3.12、NumPy 2.5.5、SciPy 1.18.1、OpenCV 5.1.0。匹配、几何采样和计时会因版本和机器而变化。

```sh
mkdir -p data
curl -fL https://codeload.github.com/openMVG/SfM_quality_evaluation/zip/348a981ef51112e9848acfb20004f4ed6fbc6ce3 -o data/strecha.zip
python frontend/sfm.py data/strecha.zip data/sfm
python bench/run.py runs/sfm data/sfm/*
python bench/trajectory.py data/strecha.zip data/sfm runs/sfm

curl -fL https://huggingface.co/datasets/pepijn223/euroc-mirror/resolve/main/V1_01_easy.zip -o data/V1_01_easy.zip
echo 'a920fe5b5e69a6ad19b32f1cfaf90ac2f59d45dfd1ca18cc9722e07684ba45fa  data/V1_01_easy.zip' | shasum -a 256 -c -
python frontend/euroc.py data/V1_01_easy.zip data/euroc
python bench/run.py runs/euroc data/euroc/*
python bench/trajectory.py data/V1_01_easy.zip data/euroc runs/euroc
```

`bench/run.py` 生成逐步日志、末步参数、相机中心、`trace.csv` 和 `summary.csv`。`bench/trajectory.py` 单独生成 `trajectory.csv`。仓库只收录表格和复现所需的元数据。运行 `python tools/report.py` 从仓库内的 [results](results) 重建 README 表格和统一 CSV，不会将本地新测量自动混入原始记录。

## 许可

源代码使用 [MIT 许可](LICENSE)。本项目不分发原始图像、传感器记录、参考轨迹或 BA 输入图。使用 KITTI 等数据时请遵循对应的署名和许可要求。

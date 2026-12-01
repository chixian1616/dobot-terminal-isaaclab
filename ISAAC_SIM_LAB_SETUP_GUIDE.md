# Windows 11 架設 Isaac Sim 6.2 + Isaac Lab 3.0 完整實戰手冊（從下載到強化學習訓練）

> 本手冊係依據目前電腦上**已實際跑通的環境**（Windows 11 + RTX 5070 Ti + Isaac Sim 6.2.0 Standalone + Isaac Lab 3.0.0 + `uv`）並對照官方 Isaac Lab 3.0 安裝文件所整理，可直接作為新電腦建置或團隊交接的標準作業文件（SOP）。

---

## 1. 系統需求與版本對應

Isaac Lab 3.0 起已全面升級至 **Python 3.12** 與 **Isaac Sim 6.2**（不再支援 Isaac Sim 5.1 及更早版本）。安裝前請先確認硬體與驅動版本符合下表：

| 項目 | 官方最低建議 | 本機實測通過規格 |
| :--- | :--- | :--- |
| **作業系統** | Windows 10 / 11 (x86_64) | Windows 11 Home 25H2 (x86_64) |
| **GPU** | NVIDIA RTX GPU（支援 RT Core，建議 ≥ 12 GB VRAM） | NVIDIA GeForce RTX 5070 Ti Laptop GPU (12 GB, `sm_120`) |
| **NVIDIA 驅動程式** | **≥ 595.97**（Windows，支援 PyTorch CUDA 13.0） | `610.88`（CUDA 13.0 / PyTorch 2.11.0+cu130） |
| **記憶體 (RAM)** | 建議 ≥ 32 GB | 32 GB |
| **硬碟空間** | 建議預留 ≥ 50 GB（SSD） | SSD |
| **Isaac Sim** | `6.2.0`（Standalone 或 pip wheel） | `6.2.0-rc.14` Standalone |
| **Isaac Lab** | `3.0.0`（`main` / `release/3.0.0`） | `3.0.0`（commit `6980e3d08`） |
| **Python** | `3.12` | `3.12.14`（使用 Isaac Sim 內建直譯器） |
| **套件管理工具** | `uv` | `uv 0.13.7`、`git 2.56.0` |

---

## 2. 整體架設流程總覽

```mermaid
flowchart TD
    A["1. 前置準備：啟用 Windows Long Paths + 安裝 Git 與 uv"] --> B["2. 下載並解壓 Isaac Sim 6.2.0 Standalone"]
    B --> C["3. git clone Isaac Lab 3.0.0 原始碼"]
    C --> D["4. 建立 _isaac_sim Directory Junction 串接兩者"]
    D --> E["5. 以 uv venv 綁定 _isaac_sim 內建 Python 3.12"]
    E --> F["6. 驗證環境：Headless 與 --viz kit 3D 視窗測試"]
    F --> G["7. 開始 RSL-RL PPO 訓練與離屏錄影驗證"]
```

---

## 3. 前置環境準備（PowerShell）

### 3.1 確認 NVIDIA 驅動版本

打開 PowerShell 執行：

```powershell
nvidia-smi
```

確認右上角 `Driver Version` 為 **595.97 以上**。若版本過舊，請先至 NVIDIA 官網更新 Game Ready 或 Studio Driver。

### 3.2 啟用 Windows 長路徑支援（Long Paths）

Isaac Sim 與 Isaac Lab 的 Omniverse 套件路徑非常深，Windows 預設 260 字元限制會導致解壓或安裝失敗。請以**系統管理員身分**開啟 PowerShell 並執行：

```powershell
New-ItemProperty -Path "HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem" -Name LongPathsEnabled -Value 1 -PropertyType DWORD -Force
```

> 執行完畢後建議重新開啟終端機（或重開機一次），確保所有子行程套用長路徑設定。

### 3.3 安裝 Git 與 `uv`

1. 若尚未安裝 Git，請下載安裝 [Git for Windows](https://git-scm.com/download/win)（安裝過程建議勾選 Enable symbolic links）。
2. 在一般 PowerShell 中安裝 `uv`（Isaac Lab 3.0 官方推薦的高速 Python 環境管理器）：

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

重新開啟 PowerShell，確認工具都已加入 `PATH`：

```powershell
git --version
uv --version
```

---

## 4. 下載與安裝 Isaac Sim 6.2.0 Standalone

> 本機實戰採用 **Isaac Sim 6.2.0 Windows Standalone 壓縮包**，優點是所有 Kit/Omniverse/PhysX 資產與 Python 3.12 完整打包、可離線穩定執行，且不會與系統其他 Python 環境衝突。

1. 前往 NVIDIA 官方 Isaac Sim 下載頁面（[Isaac Sim Download](https://docs.isaacsim.omniverse.nvidia.com/latest/installation/download.html)），下載 Windows x86_64 版本的 **Isaac Sim 6.2.0 Standalone** 壓縮檔（檔名類似 `isaac-sim-standalone-6.2.0-windows-x86_64.zip`）。
2. 將壓縮檔解壓縮至**不含中文與空白**的簡短路徑，本機實測路徑為：

```text
C:\Users\Public\isaac-sim-standalone-6.2.0-windows-x86_64
```

3. 確認解壓後的目錄內包含以下關鍵檔案：
   - `VERSION`（記錄版本如 `6.2.0-rc.14+release...`）
   - `isaac-sim.bat`（主程式啟動器）
   - `kit\python\python.exe`（Isaac Sim 內建的 Python 3.12 直譯器）

4. （可選）首次啟動驗證：可在該目錄執行 `.\isaac-sim.bat` 確認能正常開啟介面並完成首次 Shader 編譯，驗證後關閉即可。

---

## 5. 下載與架設 Isaac Lab 3.0.0

Isaac Lab 3.0 提供兩種架設路線：**路線 A（推薦，串接本機 Standalone Isaac Sim）** 與 **路線 B（官方 `uv` 一鍵下載 pip wheel）**。

### 路線 A：串接本機 Standalone Isaac Sim（推薦／本機實測架構）

#### 步驟 1：Clone Isaac Lab 原始碼

開啟 PowerShell，切換到要存放 Isaac Lab 的目錄（例如 `C:\Users\student`）：

```powershell
cd C:\Users\student
git clone https://github.com/isaac-sim/IsaacLab.git
cd C:\Users\student\IsaacLab
```

確認目前位於 `main`（對應 `3.0.0`）或所需的 release 分支：

```powershell
git status
git log -n 1 --oneline
```

#### 步驟 2：建立 `_isaac_sim` 目錄連結（Directory Junction）

在 `C:\Users\student\IsaacLab` 目錄下，建立指向 Isaac Sim Standalone 資料夾的 Junction（PowerShell 無須系統管理員權限即可建立 Junction）：

```powershell
cd C:\Users\student\IsaacLab
New-Item -ItemType Junction -Path "_isaac_sim" -Target "C:\Users\Public\isaac-sim-standalone-6.2.0-windows-x86_64"
```

> 若習慣使用命令提示字元 (`cmd.exe`)，等價指令為：
> ```cmd
> mklink /J _isaac_sim "C:\Users\Public\isaac-sim-standalone-6.2.0-windows-x86_64"
> ```

驗證連結是否正確：

```powershell
Test-Path C:\Users\student\IsaacLab\_isaac_sim\kit\python\python.exe
# 應回傳 True
```

#### 步驟 3：建立綁定 Isaac Sim Python 的 `uv` 虛擬環境

將 `.venv` 明確綁定至 `_isaac_sim\kit\python\python.exe`，並安裝 Isaac Lab 所需的 workspace 套件：

```powershell
cd C:\Users\student\IsaacLab
uv venv --clear --python C:\Users\student\IsaacLab\_isaac_sim\kit\python\python.exe
uv sync --python C:\Users\student\IsaacLab\_isaac_sim\kit\python\python.exe
```

#### 步驟 4：安裝離屏錄影與輔助套件（推薦）

若需要在 Headless 模式下輸出 MP4 訓練驗證影片（例如 `eval_video.py`），請額外將 `imageio` 與 `imageio-ffmpeg` 安裝進此 `.venv`：

```powershell
uv pip install --python C:\Users\student\IsaacLab\.venv\Scripts\python.exe imageio imageio-ffmpeg
```

> **關鍵操作守則（務必記住）**：
> 使用 Standalone + `_isaac_sim` 架構時，日後執行任何 `uv run` 指令都**務必加上 `--no-sync`**（例如 `uv run --no-sync isaaclab ...`）。
> 若漏掉 `--no-sync`，`uv` 可能會自動重新下載獨立版 CPython 覆蓋 `.venv`，導致無法與 Standalone Isaac Sim 併用並報錯（詳見第 8 節排錯）。

---

### 路線 B（替代方案）：純 `uv` 一鍵安裝（免手動下載 Standalone）

如果不想手動下載解壓 Isaac Sim Standalone 壓縮包，也可以在 Clone `IsaacLab` 後，直接透過 `uv` 自動下載官方 PyPI / NVIDIA wheel：

- **使用 Isaac Sim PhysX 引擎**（會自動下載 Isaac Sim 6.2 pip 套件）：
  ```powershell
  cd C:\Users\student\IsaacLab
  uv run --extra isaacsim isaaclab train --rl_library rsl_rl --task Isaac-Cartpole-Direct physics=isaacsim_physx
  ```
- **使用 Newton / MuJoCo Warp 物理引擎（免安裝 Isaac Sim，輕量快速）**：
  ```powershell
  cd C:\Users\student\IsaacLab
  uv run isaaclab train --rl_library rsl_rl --task Isaac-Cartpole-Direct physics=newton_mjwarp
  ```

---

## 6. 環境驗證測試

完成安裝後，請在 `C:\Users\student\IsaacLab` 目錄下執行兩項基本驗證：

### 6.1 檢查 `isaaclab` CLI 與任務列表

```powershell
cd C:\Users\student\IsaacLab
uv run --no-sync isaaclab -p scripts/environments/list_envs.py

# 若清單太長，可用 Select-String 快速搜尋特定任務（Isaac Lab 3.0 已移除 -v0 後綴）：
uv run --no-sync isaaclab -p scripts/environments/list_envs.py | Select-String "Cartpole"
```

若能列出 `Available Environments in Isaac Lab` 表格（例如 `Isaac-Cartpole-Direct`、`Isaac-Reach-Franka` 等），代表環境串接成功。執行時若看到黃字 `warning: Using incompatible environment (.venv) due to --no-sync` 屬於**正常現象**，代表 `--no-sync` 正在保護 `_isaac_sim` 綁定的 Python 環境不被覆寫。

### 6.2 跑通內建範例環境（Headless 與 3D 視窗）

1. **Headless 無頭模式測試**（快速確認物理引擎與 GPU 運算正常）：
   ```powershell
   uv run --no-sync isaaclab -p scripts/environments/zero_agent.py --task Isaac-Cartpole-Direct --num_envs 16 --headless
   ```
2. **開啟 Isaac Sim 3D 視窗測試**（Isaac Lab 3.0 預設為無頭模式，需加 `--viz kit` 開啟 3D 視窗）：
   ```powershell
   uv run --no-sync isaaclab -p scripts/environments/zero_agent.py --task Isaac-Cartpole-Direct --num_envs 4 --viz kit
   ```

> 第一次啟動 Omniverse / PhysX / Warp 時會進行 Shader 與 CUDA Kernel 編譯，可能需要等待 1～3 分鐘，之後啟動速度會大幅加快。

---

## 7. 開始強化學習訓練（RSL-RL PPO）

所有訓練指令均需在 **`C:\Users\student\IsaacLab`**（包含 `pyproject.toml` 的目錄）下執行。

### 7.1 訓練官方內建任務（快速起手式）

```powershell
cd C:\Users\student\IsaacLab

# 使用 RSL-RL PPO 訓練 Cartpole（Headless 高速訓練）
uv run --no-sync isaaclab train --rl_library rsl_rl --task Isaac-Cartpole-Direct --num_envs 256 --max_iterations 300
```

查看訓練曲線（另開一個 PowerShell 視窗）：

```powershell
cd C:\Users\student\IsaacLab
uv run --no-sync tensorboard --logdir logs/rsl_rl
```

打開瀏覽器前往 `http://localhost:6006` 即可即時監看 Reward、Episode Length 與 Loss 曲線。

---

### 7.2 訓練自訂任務（以 Dobot O 型端子夾取專案為例）

假設自訂專案位於 `C:\Users\student\.gemini\antigravity\scratch\terminal_block_6pin`，包含：
- 自訂環境模組：`dobot_terminal_rl/`（註冊任務 ID：`Dobot-Terminal-Gripper-Direct-v0`）
- 訓練腳本：`train_rsl_rl.py`
- 雙鏡頭離屏錄影腳本：`eval_video.py`

#### (1) Headless 高速正式訓練（推薦用於大量迭代）

```powershell
cd C:\Users\student\IsaacLab
uv run --no-sync isaaclab -p C:\Users\student\.gemini\antigravity\scratch\terminal_block_6pin\train_rsl_rl.py `
  --task Dobot-Terminal-Gripper-Direct-v0 `
  --headless `
  --num_envs 256 `
  --max_iterations 1000 `
  --run_name v1
```

#### (2) 開啟 3D 視窗即時監看訓練

移除 `--headless` 即可在自己的桌面終端機啟動 Isaac Sim 3D 視窗（`train_rsl_rl.py` 會自動設定 `args_cli.visualizer = ["kit"]`）：

```powershell
cd C:\Users\student\IsaacLab
uv run --no-sync isaaclab -p C:\Users\student\.gemini\antigravity\scratch\terminal_block_6pin\train_rsl_rl.py `
  --task Dobot-Terminal-Gripper-Direct-v0 `
  --num_envs 256 `
  --max_iterations 1500 `
  --run_name v6
```

> 若開啟 3D 視窗加上 256 環境時畫面渲染較吃 VRAM，建議先降 `--num_envs`（如 `64` 或 `128`）來觀察動作細節，或使用 Headless 訓練完再錄影檢視。

#### (3) 從既有 Checkpoint 接續微調訓練（Resume / Fine-tune）

```powershell
cd C:\Users\student\IsaacLab
uv run --no-sync isaaclab -p C:\Users\student\.gemini\antigravity\scratch\terminal_block_6pin\train_rsl_rl.py `
  --task Dobot-Terminal-Gripper-Direct-v0 `
  --headless `
  --num_envs 256 `
  --max_iterations 800 `
  --run_name v4_finetune `
  --resume `
  --checkpoint "C:\Users\student\.gemini\antigravity\scratch\terminal_block_6pin\logs\rsl_rl\dobot_terminal_gripper\<run_folder>\model_799.pt"
```

#### (4) Headless 離屏雙鏡頭錄影驗收（輸出 MP4）

不開 3D 視窗、背景離屏渲染全景與夾爪特寫 MP4：

```powershell
cd C:\Users\student\IsaacLab
uv run --no-sync isaaclab -p C:\Users\student\.gemini\antigravity\scratch\terminal_block_6pin\eval_video.py `
  --headless `
  --enable_cameras `
  --num_episodes 2 `
  --out_suffix _v6
```

（若要指定特定權重檔，可加上 `--checkpoint <path_to_model.pt>`；未指定時會自動尋找最新的 `.pt`。）

---

## 8. 實戰常見踩坑與排錯清單（Troubleshooting）

以下皆為在 Windows 11 + Isaac Sim 6.2 + Isaac Lab 3.0 開發過程中實際遇過並已驗證解法的問題：

### 問題 1：出現 `[ERROR] Downloaded Isaac Sim packages cannot be combined with a Python virtual environment`

- **原因**：執行 `uv run` 時忘了加 `--no-sync`，導致 `uv` 把原本綁定在 `_isaac_sim\kit\python\python.exe` 的 `.venv` 洗掉，改裝成獨立的 CPython。
- **解法**：重建 `.venv` 綁回 Isaac Sim 內建 Python，日後執行一律加上 `--no-sync`：
  ```powershell
  cd C:\Users\student\IsaacLab
  uv venv --clear --python C:\Users\student\IsaacLab\_isaac_sim\kit\python\python.exe
  uv sync --python C:\Users\student\IsaacLab\_isaac_sim\kit\python\python.exe
  # 之後執行皆加上 --no-sync：
  uv run --no-sync isaaclab -p <your_script.py>
  ```

### 問題 2：姿勢旋轉整個歪掉或上下顛倒（四元數順序陷阱）

- **原因**：**Isaac Lab 3.0 / 3.1 全面採用 `(x, y, z, w)` 四元數順序**（無旋轉為 `(0, 0, 0, 1)`），與舊版 Isaac Lab 1.x / 2.x 的 `(w, x, y, z)` 完全相反！
- **解法**：所有 `init_state.rot`、Reset 姿態、Camera `OffsetCfg.rot` 及 `isaaclab.utils.math` 運算，請統一嚴格遵守 `(x, y, z, w)`。

### 問題 3：匯入 `isaaclab.sim` 或 `pxr` 時發生 `omni.replicator.core` DLL 載入失敗

- **原因**：在 `AppLauncher(args_cli)` 初始化完成之前，就先 `import isaaclab.sim` 或 `import pxr`。
- **解法**：所有 Isaac Lab / Omniverse / USD 相關模組的 `import`，都**必須寫在 `app_launcher = AppLauncher(args_cli)` 之後**。

### 問題 4：在背景或自動化工具執行沒有 `--headless` 時看不到 3D 視窗

- **原因**：非互動式背景行程無法把 GUI 視窗顯示到 Windows 使用者桌面工作階段。
- **解法**：
  - 要即時看 3D 視窗：請直接在自己的桌面開啟 PowerShell，切到 `C:\Users\student\IsaacLab` 手動執行 `uv run --no-sync isaaclab ...`。
  - 要背景高速訓練並檢視成果：全程加 `--headless` 訓練，再用 `--headless --enable_cameras` 執行 `eval_video.py` 產出 MP4 影片觀看。

### 問題 5：自訂 USD 機械手臂多環境複製時全部疊在原點（無法套用 `env_origins`）

- **原因**：USD 內若寫死了連結世界座標的 `PhysicsFixedJoint`（例如 `root_joint`），會強行把所有複製出來的機械手臂鎖死在 `(0, 0, 0)`。
- **解法**：將 `PhysicsArticulationRootAPI` 設在手臂底座連結（如 `/robot/base_link`），移除寫死的世界固定關節，並在 Isaac Lab 的 `ArticulationCfg` 中設定 `fix_root_link=True`。

### 問題 6：離屏相機 `set_world_poses_from_view` 畫面位置不正確

- **原因**：RTX 渲染器尚未完成初始化前直接寫入 Fabric 位姿可能不會正確生效。
- **解法**：於 `InteractiveSceneCfg` 定義 `CameraCfg` 時，直接透過 `OffsetCfg(pos=..., rot=..., convention="opengl")` 帶入計算好的相機位姿（注意 `rot` 為 `(x, y, z, w)`）。

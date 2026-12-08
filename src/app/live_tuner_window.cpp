#include "app/live_tuner_window.h"
#include "common/preset_io.h"

#include <commctrl.h>
#include <commdlg.h>
#include <algorithm>
#include <cmath>
#include <cstdio>

namespace xeniphs {

namespace {

constexpr int IDC_T_PRESET        = 2001;
constexpr int IDC_T_AA            = 2002;
constexpr int IDC_T_SPLIT         = 2003;
constexpr int IDC_T_BYPASS        = 2004;
constexpr int IDC_T_SMAA_OVERRIDE = 2005;
constexpr int IDC_T_SAVE_JSON     = 2010;
constexpr int IDC_T_LOAD_JSON     = 2011;
constexpr int IDC_T_COPY_JSON     = 2012;
constexpr int IDC_T_RESET         = 2013;
constexpr int IDC_T_SLIDER_BASE   = 2100;

int ToInt(float val, float scale, int lo, int hi) {
    return std::clamp(static_cast<int>(std::lround(val / scale)), lo, hi);
}

float FromInt(int pos, float scale) {
    return static_cast<float>(pos) * scale;
}

} // namespace

LiveTunerWindow::~LiveTunerWindow() {
    Destroy();
}

int LiveTunerWindow::Scale(int px) const {
    return MulDiv(px, static_cast<int>(dpi_), 96);
}

bool LiveTunerWindow::Create(HINSTANCE hInst, HWND ownerHwnd, const UpscalerConfig& initialCfg, ConfigCallback onChanged) {
    Destroy();
    config_ = initialCfg;
    onChanged_ = std::move(onChanged);

    WNDCLASSEXW wc{};
    wc.cbSize = sizeof(wc);
    wc.lpfnWndProc = &LiveTunerWindow::WndProc;
    wc.hInstance = hInst;
    wc.hCursor = LoadCursorW(nullptr, IDC_ARROW);
    wc.hbrBackground = reinterpret_cast<HBRUSH>(COLOR_WINDOW + 1);
    wc.lpszClassName = L"XeniphsLiveTunerClass";
    RegisterClassExW(&wc);

    UINT sysDpi = GetDpiForSystem();
    dpi_ = sysDpi;
    const int winW = Scale(430);
    const int winH = Scale(660);

    const DWORD exStyle = WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_LAYERED;
    hwnd_ = CreateWindowExW(
        exStyle,
        L"XeniphsLiveTunerClass",
        L"Xeniphs Live Tuner (Ctrl+Alt+T) - Excluded from Capture",
        WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU,
        Scale(32), Scale(32), winW, winH,
        ownerHwnd, nullptr, hInst, this);
    if (!hwnd_) return false;

    // Critical: exclude the tuner panel itself from WGC capture so dragging sliders never causes feedback!
    SetWindowDisplayAffinity(hwnd_, WDA_EXCLUDEFROMCAPTURE);
    SetLayeredWindowAttributes(hwnd_, 0, 238, LWA_ALPHA);

    ApplyConfigToControls();
    return true;
}

void LiveTunerWindow::Destroy() {
    if (hwnd_) {
        DestroyWindow(hwnd_);
        hwnd_ = nullptr;
    }
    if (font_) {
        DeleteObject(font_);
        font_ = nullptr;
    }
    if (boldFont_) {
        DeleteObject(boldFont_);
        boldFont_ = nullptr;
    }
}

void LiveTunerWindow::ToggleVisible() {
    if (!hwnd_) return;
    SetVisible(!IsVisible());
}

void LiveTunerWindow::SetVisible(bool visible) {
    if (!hwnd_) return;
    if (visible) {
        ShowWindow(hwnd_, SW_SHOW);
        SetWindowPos(hwnd_, HWND_TOPMOST, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_SHOWWINDOW);
        SetForegroundWindow(hwnd_);
    } else {
        ShowWindow(hwnd_, SW_HIDE);
    }
}

bool LiveTunerWindow::IsVisible() const {
    return hwnd_ && IsWindowVisible(hwnd_);
}

void LiveTunerWindow::SyncFromConfig(const UpscalerConfig& cfg) {
    config_ = cfg;
    if (hwnd_) {
        ApplyConfigToControls();
    }
}

void LiveTunerWindow::UpdateTelemetry(const LiveTelemetry& telem, bool active) {
    if (!telemLabel_) return;
    wchar_t buf[256]{};
    if (active) {
        std::swprintf(buf, 256, L"LIVE: %.1f FPS | GPU %.2f ms | p99 %.2f ms | %s",
            telem.fps, telem.gpuMs, telem.p99FrameMs, telem.fp16Active ? L"FP16" : L"FP32");
    } else {
        std::swprintf(buf, 256, L"Idle (Start scaling with Ctrl+Alt+S to see live changes)");
    }
    SetWindowTextW(telemLabel_, buf);
}

void LiveTunerWindow::CreateControls() {
    dpi_ = GetDpiForWindow(hwnd_);

    LOGFONTW lf{};
    lf.lfHeight = -Scale(13);
    lf.lfWeight = FW_NORMAL;
    wcscpy_s(lf.lfFaceName, L"Segoe UI");
    font_ = CreateFontIndirectW(&lf);

    lf.lfWeight = FW_SEMIBOLD;
    boldFont_ = CreateFontIndirectW(&lf);

    auto makeCtrl = [&](const wchar_t* cls, const wchar_t* text, DWORD style, int x, int y, int w, int h, int id, bool bold = false) -> HWND {
        HWND ch = CreateWindowExW(0, cls, text, WS_CHILD | WS_VISIBLE | style,
            Scale(x), Scale(y), Scale(w), Scale(h),
            hwnd_, reinterpret_cast<HMENU>(static_cast<INT_PTR>(id)), GetModuleHandleW(nullptr), nullptr);
        HFONT f = bold ? boldFont_ : font_;
        if (f) SendMessageW(ch, WM_SETFONT, reinterpret_cast<WPARAM>(f), TRUE);
        return ch;
    };

    int y = 10;
    telemLabel_ = makeCtrl(L"STATIC", L"Idle", 0, 12, y, 396, 20, 0, true);
    y += 26;

    // Mode & Compare row
    makeCtrl(L"STATIC", L"Preset:", 0, 12, y + 3, 52, 20, 0);
    presetCombo_ = makeCtrl(L"COMBOBOX", L"", CBS_DROPDOWNLIST | WS_TABSTOP, 66, y, 136, 120, IDC_T_PRESET);
    SendMessageW(presetCombo_, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"Game Detail CNN"));
    SendMessageW(presetCombo_, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"Fast EASU"));

    makeCtrl(L"STATIC", L"AA:", 0, 210, y + 3, 28, 20, 0);
    aaCombo_ = makeCtrl(L"COMBOBOX", L"", CBS_DROPDOWNLIST | WS_TABSTOP, 240, y, 166, 120, IDC_T_AA);
    SendMessageW(aaCombo_, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"SMAA Ultra-Safe"));
    SendMessageW(aaCombo_, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"SMAA Fast"));
    SendMessageW(aaCombo_, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"Off"));
    y += 30;

    makeCtrl(L"STATIC", L"Split A/B:", 0, 12, y + 3, 62, 20, 0);
    splitCombo_ = makeCtrl(L"COMBOBOX", L"", CBS_DROPDOWNLIST | WS_TABSTOP, 76, y, 140, 120, IDC_T_SPLIT);
    SendMessageW(splitCombo_, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"Off (Full)"));
    SendMessageW(splitCombo_, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"Split vs Bilinear"));
    SendMessageW(splitCombo_, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"Split vs Nearest"));

    bypassChk_ = makeCtrl(L"BUTTON", L"Bypass (Ctrl+Alt+B)", BS_AUTOCHECKBOX | WS_TABSTOP, 228, y + 2, 178, 22, IDC_T_BYPASS);
    y += 28;

    int nextSliderId = IDC_T_SLIDER_BASE;
    auto addSlider = [&](const wchar_t* label, SliderRow& row, int minI, int maxI, float scale, bool isInt = false) {
        makeCtrl(L"STATIC", label, 0, 12, y + 3, 146, 20, 0);
        row.slider = makeCtrl(TRACKBAR_CLASSW, L"", TBS_HORZ | TBS_NOTICKS | WS_TABSTOP, 160, y, 186, 24, nextSliderId++);
        row.valueLabel = makeCtrl(L"STATIC", L"", SS_RIGHT, 350, y + 3, 56, 20, 0);
        row.minInt = minI;
        row.maxInt = maxI;
        row.scale = scale;
        row.isInt = isInt;
        SendMessageW(row.slider, TBM_SETRANGE, TRUE, MAKELONG(minI, maxI));
        y += 26;
    };

    addSlider(L"Split Divider Pos:", slSplitPos_, 5, 95, 0.01f);

    y += 4;
    makeCtrl(L"STATIC", L"RCAS Sharpening", 0, 12, y, 396, 18, 0, true);
    y += 20;
    addSlider(L"Sharpness:",         slSharp_,    0, 100, 0.01f);
    addSlider(L"Max Lobe Cap:",      slMaxLobe_,  50, 250, 0.001f);
    addSlider(L"Anti-Halo Guard:",   slAntiHalo_, 0, 100, 0.01f);
    addSlider(L"Noise Suppression:", slNoiseSup_, 0, 100, 0.01f);

    y += 4;
    makeCtrl(L"STATIC", L"CNN / EASU Reconstruction", 0, 12, y, 396, 18, 0, true);
    y += 20;
    addSlider(L"CNN Detail Gain:",   slCnnGain_,   0, 250, 0.01f);
    addSlider(L"EASU Hybrid Mix:",   slEasuMix_,   0, 200, 0.01f);
    addSlider(L"Text Guard:",        slTextGuard_, 0, 100, 0.01f);
    addSlider(L"Anti-Ringing:",      slAntiRing_,  0, 100, 0.01f);

    y += 4;
    smaaOverrideChk_ = makeCtrl(L"BUTTON", L"SMAA Manual Override", BS_AUTOCHECKBOX | WS_TABSTOP, 12, y, 220, 22, IDC_T_SMAA_OVERRIDE, true);
    y += 24;
    addSlider(L"Edge Threshold:",    slSmaaThresh_,  2, 30, 0.01f);
    addSlider(L"Ortho Steps:",       slSmaaSteps_,   4, 32, 1.0f, true);
    addSlider(L"Diag Steps:",        slSmaaDiag_,    0, 16, 1.0f, true);
    addSlider(L"AA Ramp Guard:",     slSmaaAaGuard_, 0, 200, 0.01f);
    addSlider(L"UI/Text Protect:",   slSmaaUiProt_,  0, 100, 0.01f);

    y += 8;
    makeCtrl(L"BUTTON", L"Save JSON...", 0, 12,  y, 94, 28, IDC_T_SAVE_JSON);
    makeCtrl(L"BUTTON", L"Load JSON...", 0, 112, y, 94, 28, IDC_T_LOAD_JSON);
    makeCtrl(L"BUTTON", L"Copy JSON",    0, 212, y, 94, 28, IDC_T_COPY_JSON);
    makeCtrl(L"BUTTON", L"Reset",        0, 312, y, 94, 28, IDC_T_RESET);
    y += 34;

    statusLabel_ = makeCtrl(L"STATIC", L"Hotkeys: Ctrl+Alt+T Tuner | Ctrl+Alt+B Bypass | Ctrl+Alt+V Split", 0, 12, y, 396, 20, 0);
}

void LiveTunerWindow::EnableSmaaControls(bool enabled) {
    EnableWindow(slSmaaThresh_.slider, enabled);
    EnableWindow(slSmaaSteps_.slider, enabled);
    EnableWindow(slSmaaDiag_.slider, enabled);
    EnableWindow(slSmaaAaGuard_.slider, enabled);
    EnableWindow(slSmaaUiProt_.slider, enabled);
}

void LiveTunerWindow::ApplyConfigToControls() {
    syncing_ = true;

    SendMessageW(presetCombo_, CB_SETCURSEL, (config_.preset == UpscalePreset::FastEasu) ? 1 : 0, 0);
    int aaSel = (config_.aaMode == AntiAliasingMode::Off) ? 2 : ((config_.aaMode == AntiAliasingMode::SmaaFast) ? 1 : 0);
    SendMessageW(aaCombo_, CB_SETCURSEL, aaSel, 0);
    SendMessageW(splitCombo_, CB_SETCURSEL, static_cast<int>(config_.tuning.splitMode), 0);
    SendMessageW(bypassChk_, BM_SETCHECK, config_.tuning.bypassUpscaler ? BST_CHECKED : BST_UNCHECKED, 0);
    SendMessageW(smaaOverrideChk_, BM_SETCHECK, config_.tuning.smaaOverride ? BST_CHECKED : BST_UNCHECKED, 0);

    auto setSl = [](SliderRow& r, float val) {
        SendMessageW(r.slider, TBM_SETPOS, TRUE, ToInt(val, r.scale, r.minInt, r.maxInt));
    };

    const auto& t = config_.tuning;
    setSl(slSplitPos_, t.splitPosition);
    setSl(slSharp_, config_.sharpness);
    setSl(slMaxLobe_, t.rcasMaxLobe);
    setSl(slAntiHalo_, t.rcasHighContrastGuard);
    setSl(slNoiseSup_, t.rcasNoiseSuppression);
    setSl(slCnnGain_, t.cnnResidualStrength);
    setSl(slEasuMix_, t.cnnEasuBlendScale);
    setSl(slTextGuard_, t.cnnTextGuardStrength);
    setSl(slAntiRing_, t.cnnAntiRinging);
    setSl(slSmaaThresh_, t.smaaThreshold);
    setSl(slSmaaSteps_, static_cast<float>(t.smaaMaxSearchSteps));
    setSl(slSmaaDiag_, static_cast<float>(t.smaaMaxDiagSteps));
    setSl(slSmaaAaGuard_, t.smaaAaGuard);
    setSl(slSmaaUiProt_, t.smaaUiProtect);

    EnableSmaaControls(t.smaaOverride);
    UpdateValueLabels();
    syncing_ = false;
}

void LiveTunerWindow::ReadControlsToConfig() {
    if (syncing_) return;

    int presetSel = static_cast<int>(SendMessageW(presetCombo_, CB_GETCURSEL, 0, 0));
    config_.preset = (presetSel == 1) ? UpscalePreset::FastEasu : UpscalePreset::GameDetailCnn;

    int aaSel = static_cast<int>(SendMessageW(aaCombo_, CB_GETCURSEL, 0, 0));
    config_.aaMode = (aaSel == 2) ? AntiAliasingMode::Off
                   : ((aaSel == 1) ? AntiAliasingMode::SmaaFast : AntiAliasingMode::SmaaUltraSafe);

    int splitSel = static_cast<int>(SendMessageW(splitCombo_, CB_GETCURSEL, 0, 0));
    config_.tuning.splitMode = (splitSel == 1) ? SplitCompareMode::Bilinear
                             : ((splitSel == 2) ? SplitCompareMode::Nearest : SplitCompareMode::Off);

    config_.tuning.bypassUpscaler = (SendMessageW(bypassChk_, BM_GETCHECK, 0, 0) == BST_CHECKED);
    config_.tuning.smaaOverride   = (SendMessageW(smaaOverrideChk_, BM_GETCHECK, 0, 0) == BST_CHECKED);
    EnableSmaaControls(config_.tuning.smaaOverride);

    auto getSl = [](const SliderRow& r) -> float {
        int pos = static_cast<int>(SendMessageW(r.slider, TBM_GETPOS, 0, 0));
        return FromInt(pos, r.scale);
    };

    auto& t = config_.tuning;
    t.splitPosition         = getSl(slSplitPos_);
    config_.sharpness       = getSl(slSharp_);
    t.rcasMaxLobe           = getSl(slMaxLobe_);
    t.rcasHighContrastGuard = getSl(slAntiHalo_);
    t.rcasNoiseSuppression  = getSl(slNoiseSup_);
    t.cnnResidualStrength   = getSl(slCnnGain_);
    t.cnnEasuBlendScale     = getSl(slEasuMix_);
    t.cnnTextGuardStrength  = getSl(slTextGuard_);
    t.cnnAntiRinging        = getSl(slAntiRing_);
    t.smaaThreshold         = getSl(slSmaaThresh_);
    t.smaaMaxSearchSteps    = static_cast<uint32_t>(std::lround(getSl(slSmaaSteps_)));
    t.smaaMaxDiagSteps      = static_cast<uint32_t>(std::lround(getSl(slSmaaDiag_)));
    t.smaaAaGuard           = getSl(slSmaaAaGuard_);
    t.smaaUiProtect         = getSl(slSmaaUiProt_);

    UpdateValueLabels();
    if (onChanged_) {
        onChanged_(config_);
    }
}

void LiveTunerWindow::UpdateValueLabels() {
    auto fmtSl = [](const SliderRow& r, const wchar_t* fmt) {
        int pos = static_cast<int>(SendMessageW(r.slider, TBM_GETPOS, 0, 0));
        wchar_t buf[32]{};
        if (r.isInt) {
            std::swprintf(buf, 32, L"%d", pos);
        } else {
            std::swprintf(buf, 32, fmt, static_cast<double>(FromInt(pos, r.scale)));
        }
        SetWindowTextW(r.valueLabel, buf);
    };

    fmtSl(slSplitPos_, L"%.0f%%");
    // Override split label to show integer percentage
    {
        int pos = static_cast<int>(SendMessageW(slSplitPos_.slider, TBM_GETPOS, 0, 0));
        wchar_t buf[32]{};
        std::swprintf(buf, 32, L"%d%%", pos);
        SetWindowTextW(slSplitPos_.valueLabel, buf);
    }
    fmtSl(slSharp_, L"%.2f");
    fmtSl(slMaxLobe_, L"%.3f");
    fmtSl(slAntiHalo_, L"%.2f");
    fmtSl(slNoiseSup_, L"%.2f");
    fmtSl(slCnnGain_, L"%.2f");
    fmtSl(slEasuMix_, L"%.2f");
    fmtSl(slTextGuard_, L"%.2f");
    fmtSl(slAntiRing_, L"%.2f");
    fmtSl(slSmaaThresh_, L"%.2f");
    fmtSl(slSmaaSteps_, L"%d");
    fmtSl(slSmaaDiag_, L"%d");
    fmtSl(slSmaaAaGuard_, L"%.2f");
    fmtSl(slSmaaUiProt_, L"%.2f");
}

void LiveTunerWindow::SetStatus(const std::wstring& msg) {
    if (statusLabel_) SetWindowTextW(statusLabel_, msg.c_str());
}

void LiveTunerWindow::SavePresetDialog() {
    wchar_t filePath[MAX_PATH] = L"xeniphs_preset.json";
    OPENFILENAMEW ofn{};
    ofn.lStructSize = sizeof(ofn);
    ofn.hwndOwner = hwnd_;
    ofn.lpstrFilter = L"JSON Presets (*.json)\0*.json\0All Files (*.*)\0*.*\0";
    ofn.lpstrFile = filePath;
    ofn.nMaxFile = MAX_PATH;
    ofn.lpstrDefExt = L"json";
    ofn.Flags = OFN_OVERWRITEPROMPT | OFN_NOCHANGEDIR;
    if (GetSaveFileNameW(&ofn)) {
        if (SaveConfigJsonFile(filePath, config_)) {
            SetStatus(L"Saved preset JSON.");
        } else {
            SetStatus(L"Failed to save preset JSON.");
        }
    }
}

void LiveTunerWindow::LoadPresetDialog() {
    wchar_t filePath[MAX_PATH] = L"";
    OPENFILENAMEW ofn{};
    ofn.lStructSize = sizeof(ofn);
    ofn.hwndOwner = hwnd_;
    ofn.lpstrFilter = L"JSON Presets (*.json)\0*.json\0All Files (*.*)\0*.*\0";
    ofn.lpstrFile = filePath;
    ofn.nMaxFile = MAX_PATH;
    ofn.Flags = OFN_FILEMUSTEXIST | OFN_NOCHANGEDIR;
    if (GetOpenFileNameW(&ofn)) {
        if (LoadConfigJsonFile(filePath, config_)) {
            ApplyConfigToControls();
            if (onChanged_) onChanged_(config_);
            SetStatus(L"Loaded preset JSON live.");
        } else {
            SetStatus(L"Failed to parse preset JSON.");
        }
    }
}

void LiveTunerWindow::CopyPresetToClipboard() {
    const std::string json = SerializeConfigToJson(config_);
    if (!OpenClipboard(hwnd_)) {
        SetStatus(L"Clipboard unavailable.");
        return;
    }
    EmptyClipboard();
    HGLOBAL hMem = GlobalAlloc(GMEM_MOVEABLE, json.size() + 1);
    if (hMem) {
        void* p = GlobalLock(hMem);
        if (p) {
            std::memcpy(p, json.c_str(), json.size() + 1);
            GlobalUnlock(hMem);
            SetClipboardData(CF_TEXT, hMem);
        }
    }
    CloseClipboard();
    SetStatus(L"Copied JSON preset to clipboard.");
}

LRESULT CALLBACK LiveTunerWindow::WndProc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam) {
    auto* self = reinterpret_cast<LiveTunerWindow*>(GetWindowLongPtrW(hwnd, GWLP_USERDATA));
    switch (msg) {
    case WM_CREATE: {
        auto* cs = reinterpret_cast<CREATESTRUCTW*>(lParam);
        self = reinterpret_cast<LiveTunerWindow*>(cs->lpCreateParams);
        SetWindowLongPtrW(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(self));
        self->hwnd_ = hwnd;
        self->CreateControls();
        return 0;
    }
    case WM_COMMAND: {
        if (!self) break;
        const int id = LOWORD(wParam);
        const int code = HIWORD(wParam);
        if (id == IDC_T_SAVE_JSON) {
            self->SavePresetDialog();
        } else if (id == IDC_T_LOAD_JSON) {
            self->LoadPresetDialog();
        } else if (id == IDC_T_COPY_JSON) {
            self->CopyPresetToClipboard();
        } else if (id == IDC_T_RESET) {
            UpscalerConfig defaults{};
            self->config_.preset = defaults.preset;
            self->config_.aaMode = defaults.aaMode;
            self->config_.sharpness = defaults.sharpness;
            self->config_.tuning = defaults.tuning;
            self->ApplyConfigToControls();
            if (self->onChanged_) self->onChanged_(self->config_);
            self->SetStatus(L"Reset to V2 defaults.");
        } else if (id == IDC_T_BYPASS || id == IDC_T_SMAA_OVERRIDE ||
                   ((id == IDC_T_PRESET || id == IDC_T_AA || id == IDC_T_SPLIT) && code == CBN_SELCHANGE)) {
            self->ReadControlsToConfig();
        }
        return 0;
    }
    case WM_HSCROLL: {
        if (self) {
            self->ReadControlsToConfig();
        }
        return 0;
    }
    case WM_CLOSE: {
        if (self) self->SetVisible(false);
        return 0;
    }
    }
    return DefWindowProcW(hwnd, msg, wParam, lParam);
}

} // namespace xeniphs

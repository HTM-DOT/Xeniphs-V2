#pragma once

#include "common/types.h"
#include <windows.h>
#include <cstdint>

namespace xeniphs {

class OverlayWindow {
public:
    OverlayWindow() = default;
    ~OverlayWindow();

    OverlayWindow(const OverlayWindow&) = delete;
    OverlayWindow& operator=(const OverlayWindow&) = delete;

    // Creates a borderless click-through WDA_EXCLUDEFROMCAPTURE overlay covering the monitor of targetHwnd.
    bool Create(HWND targetHwnd);
    void Destroy();

    HWND Hwnd() const { return hwnd_; }
    uint32_t Width() const { return width_; }
    uint32_t Height() const { return height_; }
    const RECT& MonitorRect() const { return monitorRect_; }

    // Confines cursor to target client area when enabled and target is foreground; releases otherwise.
    void UpdateCursorClip(bool enableClip, HWND targetHwnd);
    bool IsCursorClipped() const { return cursorClipped_; }
    static void ReleaseCursorClip();

    // Message pump helper if overlay is owned by worker thread
    void PumpMessages();

private:
    static LRESULT CALLBACK WndProc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam);

    HWND hwnd_ = nullptr;
    ATOM classAtom_ = 0;
    RECT monitorRect_{0, 0, 1920, 1080};
    uint32_t width_ = 1920;
    uint32_t height_ = 1080;
    bool cursorClipped_ = false;
};

} // namespace xeniphs

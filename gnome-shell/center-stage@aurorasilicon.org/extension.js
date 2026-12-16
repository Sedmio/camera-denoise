// SPDX-License-Identifier: MIT
// Center Stage Quick Settings toggle for aurora-camera-denoise.
//
// Shows a "Center Stage" toggle in GNOME Quick Settings only when a running
// aurora-camera-denoise PipeWire node advertises camera.framing.supported=true.
// Refreshes on enable and whenever Quick Settings opens (no background polling).

import Gio from 'gi://Gio';
import GObject from 'gi://GObject';

import * as Main from 'resource:///org/gnome/shell/ui/main.js';
import * as QuickSettings from 'resource:///org/gnome/shell/ui/quickSettings.js';
import {Extension} from 'resource:///org/gnome/shell/extensions/extension.js';

import {
    framingControlArg,
    parseCtlStatus,
    subtitleForState,
} from './status.js';

const CTL_BIN = 'aurora-camera-denoise';

const CenterStageToggle = GObject.registerClass(
class CenterStageToggle extends QuickSettings.QuickToggle {
    _init(onToggle) {
        super._init({
            title: 'Center Stage',
            iconName: 'camera-web-symbolic',
            toggleMode: false,
            visible: false,
        });
        this._onToggle = onToggle;
        this.connect('clicked', () => {
            if (this._onToggle)
                this._onToggle();
        });
    }

    applyState(state) {
        this.visible = Boolean(state && state.supported);
        this.checked = Boolean(state && state.supported && state.active);
        this.subtitle = subtitleForState(state);
    }
});

const CenterStageIndicator = GObject.registerClass(
class CenterStageIndicator extends QuickSettings.SystemIndicator {
    _init(onToggle) {
        super._init();
        this.toggle = new CenterStageToggle(onToggle);
        this.quickSettingsItems.push(this.toggle);
    }

    destroy() {
        for (const item of this.quickSettingsItems)
            item.destroy();
        this.quickSettingsItems = [];
        this.toggle = null;
        super.destroy();
    }
});

export default class CenterStageExtension extends Extension {
    enable() {
        this._destroyed = false;
        this._busy = false;
        this._state = parseCtlStatus('');
        this._cancellable = null;
        this._menuSignalId = 0;

        this._indicator = new CenterStageIndicator(() => this._toggleFraming());
        Main.panel.statusArea.quickSettings.addExternalIndicator(this._indicator);

        const menu = Main.panel.statusArea.quickSettings.menu;
        if (menu) {
            this._menuSignalId = menu.connect('open-state-changed', (_m, isOpen) => {
                if (isOpen)
                    this._refresh();
            });
        }

        this._refresh();
    }

    disable() {
        this._destroyed = true;
        this._cancelPending();

        const menu = Main.panel.statusArea.quickSettings?.menu;
        if (menu && this._menuSignalId) {
            menu.disconnect(this._menuSignalId);
            this._menuSignalId = 0;
        }

        if (this._indicator) {
            this._indicator.destroy();
            this._indicator = null;
        }

        this._state = null;
        this._busy = false;
    }

    _cancelPending() {
        if (this._cancellable) {
            this._cancellable.cancel();
            this._cancellable = null;
        }
    }

    _runCtl(arg, onDone) {
        if (this._destroyed)
            return;

        this._cancelPending();
        const cancellable = new Gio.Cancellable();
        this._cancellable = cancellable;

        let proc;
        try {
            proc = Gio.Subprocess.new(
                [CTL_BIN, '--ctl', arg],
                Gio.SubprocessFlags.STDOUT_PIPE | Gio.SubprocessFlags.STDERR_PIPE
            );
        } catch (_err) {
            if (this._cancellable === cancellable)
                this._cancellable = null;
            onDone(false, '');
            return;
        }

        proc.communicate_utf8_async(null, cancellable, (source, res) => {
            if (this._cancellable === cancellable)
                this._cancellable = null;
            if (this._destroyed || cancellable.is_cancelled())
                return;

            try {
                const [, stdout] = source.communicate_utf8_finish(res);
                onDone(source.get_successful(), stdout ?? '');
            } catch (_err) {
                onDone(false, '');
            }
        });
    }

    _refresh() {
        if (this._destroyed || this._busy)
            return;

        this._runCtl('status', (ok, stdout) => {
            if (this._destroyed || !this._indicator?.toggle)
                return;
            this._state = ok ? parseCtlStatus(stdout) : parseCtlStatus('');
            this._indicator.toggle.applyState(this._state);
        });
    }

    _toggleFraming() {
        if (this._destroyed || this._busy || !this._indicator?.toggle)
            return;

        this._busy = true;
        this._indicator.toggle.reactive = false;
        const arg = framingControlArg(this._state?.active);

        this._runCtl(arg, (ok, stdout) => {
            this._busy = false;
            if (this._destroyed || !this._indicator?.toggle)
                return;

            this._indicator.toggle.reactive = true;
            if (ok) {
                this._state = parseCtlStatus(stdout);
                this._indicator.toggle.applyState(this._state);
            } else {
                this._refresh();
            }
        });
    }
}

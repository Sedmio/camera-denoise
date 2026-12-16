// SPDX-License-Identifier: MIT
// Pure parsing and state helpers for the Center Stage GNOME Shell extension.

export function parseCtlStatus(output) {
    const state = {
        supported: false,
        active: false,
        nodeCount: 0,
        zoom: 0,
    };

    if (typeof output !== 'string' || !output.trim())
        return state;

    for (const rawLine of output.split(/\r?\n/)) {
        const line = rawLine.trim();
        if (!line)
            continue;

        const fields = Object.create(null);
        for (const token of line.split(/\s+/)) {
            const eq = token.indexOf('=');
            if (eq <= 0)
                continue;
            fields[token.slice(0, eq)] = token.slice(eq + 1);
        }

        if (!('framing.supported' in fields))
            continue;

        state.nodeCount += 1;
        if (fields['framing.supported'] !== 'true')
            continue;

        const firstSupported = !state.supported;
        state.supported = true;
        if (fields.framing === 'on')
            state.active = true;

        if (firstSupported && fields.zoom !== undefined) {
            const z = Number.parseFloat(fields.zoom);
            if (Number.isFinite(z) && z >= 0)
                state.zoom = z;
        }
    }

    return state;
}

export function framingControlArg(currentlyActive) {
    return currentlyActive ? 'framing=off' : 'framing=on';
}

export function subtitleForState(state) {
    if (!state || !state.supported || !state.active)
        return null;
    if (state.zoom > 0)
        return `${state.zoom.toFixed(1)}x`;
    return 'Auto';
}

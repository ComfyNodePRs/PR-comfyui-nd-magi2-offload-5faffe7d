// Filters the preview and refiner dropdowns to the selected aspect, and keeps
// the two lists on the same step. The strings stay "9:16 | 384×672": that is
// what the backend list contains, so the prompt still validates. The aspect
// widget may read "9:16 (portrait)"; only the ratio is used as the prefix.
import { app } from "../../scripts/app.js";

const DEFAULTS = {
    "9:16": ["9:16 | 384×672", "9:16 | 816×1440"],
    "16:9": ["16:9 | 672×384", "16:9 | 1440×816"],
    "3:2": ["3:2 | 672×448", "3:2 | 1440×960"],
    "2:3": ["2:3 | 448×672", "2:3 | 960×1440"],
    "3:4": ["3:4 | 384×512", "3:4 | 816×1088"],
    "4:3": ["4:3 | 512×384", "4:3 | 1088×816"],
    "1:1": ["1:1 | 512×512", "1:1 | 1088×1088"],
    "21:9": ["21:9 | 784×336", "21:9 | 1680×720"],
    "9:21": ["9:21 | 336×784", "9:21 | 720×1680"],
};

function aspectKey(value) {
    const text = String(value ?? "").trim();
    const cut = text.indexOf(" (");
    return (cut === -1 ? text : text.slice(0, cut)).trim();
}

function comboValues(widget) {
    const values = widget?.options?.values;
    if (typeof values === "function") {
        const listed = values();
        return Array.isArray(listed) ? listed.slice() : [];
    }
    return Array.isArray(values) ? values.slice() : [];
}

function setComboValues(widget, values) {
    const options = widget.options || (widget.options = {});
    try {
        options.values = values;
    } catch {
        widget.options = Object.assign({}, options, { values });
    }
}

function bindAspectNode(node) {
    const aspect = node.widgets?.find((widget) => widget.name === "aspect");
    const preview = node.widgets?.find((widget) => widget.name === "preview");
    const refiner = node.widgets?.find((widget) => widget.name === "refiner");
    if (!aspect || !preview || !refiner) return;
    if (!aspect.__magi2All) {
        aspect.__magi2All = comboValues(aspect);
        preview.__magi2All = comboValues(preview);
        refiner.__magi2All = comboValues(refiner);
    }

    let busy = false;
    const sync = (source) => {
        if (busy) return;
        busy = true;
        try {
            const selected = aspectKey(aspect.value);
            const prefix = `${selected} | `;
            const previewOptions = preview.__magi2All.filter((value) => String(value).startsWith(prefix));
            const refinerOptions = refiner.__magi2All.filter((value) => String(value).startsWith(prefix));
            if (!previewOptions.length || !refinerOptions.length) return;
            setComboValues(preview, previewOptions);
            setComboValues(refiner, refinerOptions);
            const fallback = DEFAULTS[selected] || [previewOptions[0], refinerOptions[0]];
            if (source === "aspect" || !previewOptions.includes(preview.value)) {
                preview.value = previewOptions.includes(fallback[0]) ? fallback[0] : previewOptions[0];
            }
            if (source === "refiner") {
                const refinerIndex = refinerOptions.indexOf(refiner.value);
                if (refinerIndex >= 0) preview.value = previewOptions[refinerIndex];
            }
            const paired = previewOptions.indexOf(preview.value);
            if (paired >= 0) refiner.value = refinerOptions[paired];
            else if (!refinerOptions.includes(refiner.value)) refiner.value = fallback[1];
        } finally {
            busy = false;
        }
    };

    if (!aspect.__magi2Hooked) {
        const hook = (widget, source) => {
            const previous = widget.callback;
            widget.callback = function () {
                sync(source);
                return previous?.apply(this, arguments);
            };
        };
        hook(aspect, "aspect");
        hook(preview, "preview");
        hook(refiner, "refiner");
        aspect.__magi2Hooked = true;
    }
    sync("load");
}

app.registerExtension({
    name: "nd.magi2.aspectSize",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData?.name !== "MAGI2AspectSize") return;
        const created = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const result = created?.apply(this, arguments);
            bindAspectNode(this);
            return result;
        };
        const configured = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function () {
            const result = configured?.apply(this, arguments);
            bindAspectNode(this);
            return result;
        };
    },
});

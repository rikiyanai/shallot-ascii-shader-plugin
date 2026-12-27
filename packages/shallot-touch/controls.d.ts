/**
 * Engine-neutral mobile input surface.
 *
 * This module owns only DOM input and normalized intent. It never imports an
 * engine, dispatches keyboard events, changes a camera/actor pose, or claims
 * the canvas's right-side look gesture.
 */
export interface MobileActionSpec {
    readonly label?: string;
    readonly ariaLabel?: string;
    readonly onPress: (event: PointerEvent) => void;
    /** Optional matching end callback for held actions such as Attack. */
    readonly onRelease?: (event: PointerEvent) => void;
    /** Called instead of onRelease when the pointer is cancelled or ownership is lost. */
    readonly onCancel?: () => void;
}
export type MobileAction = MobileActionSpec | ((event: PointerEvent) => void);
export interface MobileControlsOptions {
    readonly parent?: HTMLElement;
    readonly active: boolean | (() => boolean);
    readonly onMove: (x: number, y: number) => void;
    readonly actions?: Readonly<Record<string, MobileAction>>;
    /** Override matchMedia('(pointer: coarse)') for hosts and deterministic tests. */
    readonly coarsePointer?: boolean;
    /** Dedicated game controls can be visible before the first gesture on touch devices. */
    readonly showOnMount?: boolean;
    readonly deadzone?: number;
    /** Reserve space for an existing composition's bottom toolbar. */
    readonly bottomInset?: number;
    /** Cluster flight actions beside the stick, leaving the right side for look/fire. */
    readonly actionAlign?: 'start' | 'end';
}
export interface MobileControlsHandle {
    readonly element: HTMLElement;
    readonly joystick: HTMLElement;
    readonly knob: HTMLElement;
    readonly actionButtons: Readonly<Record<string, HTMLButtonElement>>;
    readonly mounted: boolean;
    refresh(): void;
    reset(): void;
    setActive(active: boolean): void;
    dispose(): void;
}
/** UI typography only: the native drawing's font and glyph bank are untouched. */
export declare function applyMobileUiAppearance(element: HTMLElement): void;
/** A held control must stay a control. Cancelling pointerdown does not stop a phone's own
 * long press, which selects the nearest text and opens the magnifier; cancelling the touch does. */
export declare function keepHeldControl(element: HTMLElement, listen?: (type: string, listener: EventListener, options?: AddEventListenerOptions) => void): void;
export declare function supportsTouchControls(view?: Window | null | undefined): boolean;
export declare function mountMobileControls(options: MobileControlsOptions): MobileControlsHandle;

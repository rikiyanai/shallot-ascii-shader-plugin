/** CameraViewport is in backing pixels. Keep the rectangle with its own
 * text page, even when the host canvas and inset have different densities. */
export interface TextViewport {
    x: number;
    y: number;
    width: number;
    height: number;
}
interface Page {
    frame: number;
    viewport?: TextViewport;
}
interface Reader<T extends Page> {
    displayText?: () => Promise<T[]>;
    suspendText?: () => void;
}
export declare function attachTextViewports<T extends Page>(base: Reader<T>, insets: ReadonlyMap<number, {
    reader: Reader<T>;
    rect: TextViewport;
}>): void;
/** Optional single-glyph locator for a camera whose physical marker can be
 * smaller than a text cell. Authoring chooses the camera and tracked entity. */
export declare const CameraLocators: {
    create: () => Map<number, number>;
};
export declare function locatorLabel(camera: number, entity: number, m: Float32Array, x: number, y: number, z: number, width: number, height: number): {
    id: string;
    reference: number;
    text: string;
    anchor: number[];
    pivot: number[];
    justify: number;
    maxEmWidth: number;
    depthBias: number;
    opacity: number;
    color: number;
    camera: string;
} | undefined;
export {};

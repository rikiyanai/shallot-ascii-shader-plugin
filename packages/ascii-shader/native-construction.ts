import type {NativeFrame as NativePageFrame} from './native-page.ts';
import type {NativeSupport} from './native-presentation.ts';
export type {NativeGlyph} from './native-page.ts';
export interface NativeWord {readonly x:number;readonly row:number;readonly text:string;readonly advance:number;readonly features:readonly string[];readonly role:string}
export interface ConstructionMetrics {
 readonly compositionMs:number;readonly realizationMs:number;readonly cpuFrameMs:number;readonly cpuFrameScope:string;
 readonly subjects:number;readonly sourceSubjects:number;readonly farStripCount:number;readonly publishedFarStripCount:number;
 readonly layoutDroppedShare:number|null;readonly dotShare:number;readonly repeatedRampTokens:number;readonly wholeEntries:readonly string[];
}
export interface NativeFrame extends NativePageFrame {
 readonly words:readonly NativeWord[];readonly sourceLines:number;readonly omitted:readonly string[];
 readonly supportOwners:ReadonlyMap<string,readonly string[]>;readonly supportRelations:ReadonlyMap<string,readonly string[]>;
 readonly directSupports:ReadonlyMap<string,NativeSupport>;readonly metrics:ConstructionMetrics;
}

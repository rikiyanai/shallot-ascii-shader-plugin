import type {SurfaceField} from './surface-fields.ts';

export interface FieldSample {
 readonly source:number;readonly owner:number;readonly depth:number;
 readonly kind:'entity'|'producer-row';readonly hasUV:boolean;
 readonly uv:readonly [number,number];readonly normal:readonly [number,number,number];
 readonly radiance:readonly [number,number,number,number];
 readonly appearance?:readonly [number,number,number];
}
export interface CompletedField {
 readonly width:number;readonly height:number;readonly source:SurfaceField;
 /** Exact occupied source/owner rows. Key = source domain | producer bit31;
  * UV bit29 is not identity. Scans identities/depth only, never image tone. */
 visibleOwners?():ReadonlyMap<number,ReadonlySet<number>>;
 sample(x:number,y:number):FieldSample|undefined;
}
export interface DrawingFieldView {
 readonly pose?:{readonly eye:readonly number[];readonly forward:readonly number[];readonly focalPixels:number;readonly perspective:boolean};
 readonly field:CompletedField;readonly camera:string;
 readonly rect:{readonly x:number;readonly y:number;readonly width:number;readonly height:number};
 readonly owners:ReadonlyMap<number,number>;
 /** Unit direction toward the scene's brightest directional light at this
  * submission (the D10 band light); absent when the scene has none. */
 readonly light?:readonly number[];
 /** The scene's own fog medium at this submission (extinction density,
  * height base, height falloff); absent when the scene has none. */
 readonly fog?:readonly number[];
}

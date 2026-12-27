// The light that a camera's drawing is shaded by: one sun, its lamps, the fog.
import { ColorGrading, DirectionalLight, Fog, GlobalTransform, PointLight, SpotLight, VolumetricLight } from '@dylanebert/shallot';
const mostLamps = 32;
/** `shown` says whether the camera sees an entity's layers. */
export function sceneLight(world, camera, shown) {
    const { translation, rotation } = world.storage(GlobalTransform);
    // Shallot's source direction is local +Z, opposite to the light's travel.
    const direction = (id) => {
        const x = rotation.x.get(id), y = rotation.y.get(id), z = rotation.z.get(id), w = rotation.w.get(id);
        return [2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)];
    };
    let sun = -1, brightness = 0, casts = false;
    const lights = world.storage(DirectionalLight);
    for (const id of world.query([DirectionalLight, GlobalTransform])) {
        if (!shown(id))
            continue;
        const power = lights.illuminance.get(id), caster = !!lights.shadowMapsEnabled.get(id);
        if (power <= 0 || (casts && !caster))
            continue;
        if ((caster && !casts) || power > brightness || (power === brightness && id < sun)) {
            sun = id;
            brightness = power;
            casts = caster;
        }
    }
    let fog;
    for (const id of world.query([Fog])) {
        const f = world.storage(Fog);
        fog = [f.density.get(id) * (f.absorption.get(id) + f.scattering.get(id)), f.heightBase.get(id), f.heightFalloff.get(id)];
        break;
    }
    const lamps = [0, world.has(camera, ColorGrading) ? world.storage(ColorGrading).exposure.get(camera) : 0, 0, 0];
    for (const type of [PointLight, SpotLight])
        for (const id of world.query([type, GlobalTransform])) {
            if (lamps[0] >= mostLamps || !shown(id))
                continue;
            const lamp = world.storage(type), range = lamp.range.get(id), power = lamp.intensity.get(id);
            if (range <= 0 || power <= 0)
                continue;
            const [x, y, z] = direction(id);
            const spot = type === SpotLight ? world.storage(SpotLight) : undefined;
            const outer = spot ? Math.cos(spot.outerAngle.get(id)) : -2;
            const inner = spot ? Math.max(outer + .0001, Math.cos(spot.innerAngle.get(id))) : 1;
            lamps.push(translation.x.get(id), translation.y.get(id), translation.z.get(id), range * range, -x, -y, -z, outer, power / 10000, inner, world.has(id, VolumetricLight) ? 1 : 0, 0);
            lamps[0]++;
        }
    return { light: sun >= 0 ? direction(sun) : undefined, casts, fog, lighting: new Float32Array(lamps) };
}

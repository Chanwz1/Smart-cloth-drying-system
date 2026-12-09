const instances = new WeakMap();
const duration = 6800;
const pickups = [
    { colour: "coral", time: 0.24, drop: "translate(10px, 84px) scale(.38)" },
    { colour: "gold", time: 0.42, drop: "translate(10px, 78px) scale(.38)" },
    { colour: "blue", time: 0.60, drop: "translate(10px, 85px) scale(.38)" },
];

function collect(scene, reduceMotion) {
    if (reduceMotion) {
        scene.dataset.stage = "sheltered";
        return [];
    }

    scene.dataset.stage = "collecting";
    const timings = { duration, fill: "both" };
    const walk = [
        [0, 510, 0], [.10, 510, 0], [.17, 410, 1], [.23, 324, 1], [.31, 324, 1],
        [.41, 224, 1], [.49, 224, 1], [.59, 124, 1], [.67, 124, 1],
        [.91, 590, 1], [1, 626, 0],
    ].map(([offset, x, opacity]) => ({ offset, transform: `translate(${x}px, 306px)`, opacity }));
    const travel = scene.querySelector(".collector").animate(walk, timings);
    travel.onfinish = () => { scene.dataset.stage = "sheltered"; };
    const animations = [travel];
    const reach = [{ offset: 0, opacity: 0 }];

    for (const { colour, time, drop } of pickups) {
        const garment = scene.querySelector(`[data-colour="${colour}"]`);
        animations.push(garment.animate([
            { offset: 0, transform: "none", opacity: 1 },
            { offset: time, transform: "none", opacity: 1, easing: "ease-in-out" },
            { offset: time + .021, transform: "translateY(-12px) rotate(8deg)", opacity: 1 },
            { offset: time + .061, transform: drop, opacity: .65 },
            { offset: time + .066, transform: drop, opacity: 0 },
            { offset: 1, transform: drop, opacity: 0 },
        ], timings));
        animations.push(scene.querySelector(`.basket-cloth.${colour}`).animate([
            { offset: 0, opacity: 0 }, { offset: time + .051, opacity: 0 },
            { offset: time + .069, opacity: 1 }, { offset: 1, opacity: 1 },
        ], timings));
        reach.push({ offset: time - .044, opacity: 0 }, { offset: time - .015, opacity: 1 },
            { offset: time + .011, opacity: 1 }, { offset: time + .053, opacity: 0 });
    }

    reach.push({ offset: 1, opacity: 0 });
    animations.push(scene.querySelector(".arm-reach").animate(reach, timings));
    animations.push(scene.querySelector(".arm-rest").animate(reach.map(frame => (
        { ...frame, opacity: 1 - frame.opacity }
    )), timings));
    return animations;
}

export default function ({ data, parentElement }) {
    const scene = parentElement.querySelector(".laundry-hero");
    scene.querySelector("h2").textContent = data.message;
    scene.dataset.state = data.state;
    const weather = { warning_transition: "storm", currently_raining: "rain" }[data.state] ?? "dry";
    const previousWeather = scene.dataset.weather;
    if (weather === previousWeather) return;

    const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
    const oldAnimations = instances.get(scene) ?? [];
    // Commit the dry pose before the first storm so the CSS layers can transition.
    scene.getBoundingClientRect();
    scene.dataset.weather = weather;

    if (weather === "dry") {
        oldAnimations.forEach(animation => animation.cancel());
        instances.delete(scene);
        scene.dataset.stage = "outdoors";
        if (!reduced) {
            scene.querySelectorAll(".garment").forEach(garment => garment.animate(
                [{ opacity: .15 }, { opacity: 1 }], { duration: 560, easing: "ease-out" }
            ));
        }
        return;
    }

    const animations = previousWeather === "dry" ? collect(scene, reduced) : oldAnimations;
    // A live rain report speeds up the same collection sequence, even mid-transition.
    animations.forEach(animation => animation.updatePlaybackRate(weather === "rain" ? 1.8 : 1));
    instances.set(scene, animations);
}

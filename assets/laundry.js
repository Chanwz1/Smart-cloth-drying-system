const instances = new WeakMap();
const duration = 6800;
const pickups = [
    { colour: "coral", time: 0.24, drop: "translate(10px, 84px) scale(.38)" },
    { colour: "gold", time: 0.42, drop: "translate(10px, 78px) scale(.38)" },
    { colour: "blue", time: 0.60, drop: "translate(10px, 85px) scale(.38)" },
];
const context = {
    warning_transition: "Next-hour forecast · Rain risk is high",
    outside_safe: "Next-hour forecast · Rain risk is low",
    currently_raining: "Current conditions · Rain reported by Open-Meteo",
    entered_rain: "Manual conditions · Rainfall entered for this hour",
};

function clothesSequence(scene) {
    const timings = { duration, fill: "both" };
    const walk = [
        [0, 510, 0], [.10, 510, 0], [.17, 410, 1], [.23, 324, 1], [.31, 324, 1],
        [.41, 224, 1], [.49, 224, 1], [.59, 124, 1], [.67, 124, 1],
        [.93, 608, 1], [1, 630, 0],
    ].map(([offset, x, opacity]) => ({ offset, transform: `translate(${x}px, 306px)`, opacity }));
    const travel = scene.querySelector(".collector").animate(walk, timings);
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

function applyRecommendation(scene, data) {
    const heading = scene.querySelector("h2");
    if (heading.textContent !== data.message) heading.textContent = data.message;
    const caption = scene.querySelector(".laundry-context");
    const description = data.description ?? context[data.state] ?? "";
    if (caption.textContent !== description) caption.textContent = description;
    scene.dataset.state = data.state;
    const weather = { warning_transition: "storm", currently_raining: "rain", entered_rain: "rain" }[data.state] ?? "dry";
    const previousWeather = scene.dataset.weather;
    if (weather === previousWeather) return;

    scene.dataset.weather = weather;
    const dry = weather === "dry";
    let animations = instances.get(scene);
    const finish = () => {
        scene.dataset.stage = dry ? "outdoors" : "sheltered";
        if (dry) {
            animations?.forEach(animation => animation.cancel());
            instances.delete(scene);
        }
    };
    const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (reduced) {
        animations?.forEach(animation => animation.cancel());
        instances.delete(scene);
        finish();
        return;
    }
    if (!animations) {
        if (dry) {
            finish();
            return;
        }
        animations = clothesSequence(scene);
        instances.set(scene, animations);
    }
    const [travel] = animations;
    if (!dry && scene.dataset.stage === "sheltered") return;
    scene.dataset.stage = dry ? "hanging" : "collecting";
    travel.onfinish = finish;
    for (const animation of animations) {
        animation.updatePlaybackRate(dry ? -1.35 : weather === "rain" ? 1.8 : 1);
        animation.play();
    }
}

export default function ({ data, parentElement }) {
    const scene = parentElement.querySelector(".laundry-hero");
    const initial = !scene.dataset.period;
    scene.dataset.period = data.period;
    if (initial) scene.getBoundingClientRect(); // Set the sky before transitioning into the weather state.
    applyRecommendation(scene, data);

    if (!data.timezone) return;
    // Update the lighting while the page stays open without refreshing weather or the prediction.
    const malaysiaHour = new Intl.DateTimeFormat("en-GB", { hour: "2-digit", hourCycle: "h23", timeZone: data.timezone });
    function updateLighting() {
        const hour = Number(malaysiaHour.format(new Date()));
        const [, period] = data.periodStarts.find(([start]) => hour >= start);
        if (scene.dataset.period !== period) scene.dataset.period = period;
    }
    updateLighting();
    const clock = setInterval(updateLighting, 15000);
    return () => clearInterval(clock);
}

// bot/bot.js
'use strict';

const mineflayer = require('mineflayer');
const { Vec3 } = require('vec3');
const WebSocket = require('ws');

let viewer = null;
let puppeteer = null;

try {
    viewer = require('prismarine-viewer').mineflayer;
} catch (err) {
    console.log('[VIEWER] prismarine-viewer not installed');
}

try {
    puppeteer = require('puppeteer');
} catch (err) {
    console.log('[SCREENSHOT] puppeteer not installed');
}


// ============================================================
// CONFIG
// ============================================================

const MC_HOST = '172.20.48.1';
const MC_PORT = 25565;
const MC_VERSION = '1.16.5';
const BOT_USERNAME = 'RL_Bot';

const WS_PORT = 8765;

// ============================================================
// RESET POSITION
// ============================================================
//
// 這是希望 RL 每個 episode 開始的位置。
// Y 不一定直接使用，而是會在附近尋找安全高度。
//

// 'spawn' = record first safe spawn position; 'target' = use fixed training coordinates.
// Switch to 'target' once the target chunk is proven accessible.
const RESET_MODE = process.env.RL_RESET_MODE || 'spawn';
const RESET_RADIUS = 6;
const RESET_CHUNK_WAIT_MS = 5000;
let initialSpawnPosition = null;

const RESET_POSITION = {
    x: -136.5,
    y: 60,
    z: -107.5
};

const RESET_SPAWN_BLOCK = {
    x: -137,
    y: 60,
    z: -108
};

const RESET_SEARCH_MIN_Y = 2;
const RESET_SEARCH_MAX_Y = 180;

const RESET_WAIT_AFTER_KILL_MS = 1500;
const RESET_WAIT_AFTER_TP_MS = 1000;
const RESET_STABLE_CHECKS = 5;

const ACTION_DURATION_MS = 100;

const LOOK_YAW_STEP = 0.12;
const LOOK_PITCH_STEP = 0.08;

const VIEWER_PORT = 3000;

const SCREENSHOT_WIDTH = 320;
const SCREENSHOT_HEIGHT = 240;


// ============================================================
// ACTION
// ============================================================
//
// [0] move
//     0 none
//     1 forward
//     2 backward
//
// [1] strafe
//     0 none
//     1 left
//     2 right
//
// [2] jump
//     0/1
//
// [3] sprint
//     0/1
//
// [4] look_x
//     0 none
//     1 left
//     2 right
//
// [5] look_y
//     0 none
//     1 up
//     2 down
//
// [6] interaction
//     0 none
//     1 dig
//     2 place
//     3 craft
//     4 reserved
//
// ============================================================

const ACTION_SHAPE = [3, 3, 2, 2, 3, 3, 5];


// ============================================================
// GLOBAL STATE
// ============================================================

let bot = null;
let botReady = false;
let stateInvalid = false;
let shuttingDown = false;

let firstSpawnDone = false;
let isRespawningAfterDeath = false;
let isResetting = false;
let connectionEnded = false;

let reconnectTimer = null;
let deathRespawnTimer = null;

let actionCount = 0;

let lastAction = [
    0, 0, 0, 0, 0, 0, 0
];

let wss = null;

let actionExecuting = false;

let viewerStarted = false;

let browser = null;
let browserPage = null;


// ============================================================
// UTIL
// ============================================================

function sleep(ms) {
    return new Promise(resolve => setTimeout(resolve, ms));
}

function safeNumber(value, fallback = 0) {
    return Number.isFinite(Number(value))
        ? Number(value)
        : fallback;
}

function isValidVec3(pos) {
    return pos &&
        Number.isFinite(pos.x) &&
        Number.isFinite(pos.y) &&
        Number.isFinite(pos.z);
}

function vectorDistance(a, b) {
    if (!isValidVec3(a) || !isValidVec3(b)) {
        return 0;
    }

    return Math.sqrt(
        Math.pow(a.x - b.x, 2) +
        Math.pow(a.y - b.y, 2) +
        Math.pow(a.z - b.z, 2)
    );
}


// ============================================================
// WEBSOCKET
// ============================================================

function send(ws, data) {
    if (!ws) return;

    if (ws.readyState !== WebSocket.OPEN) {
        return;
    }

    try {
        ws.send(JSON.stringify(data));
    } catch (err) {
        console.error(
            '[WS] Send error:',
            err.message
        );
    }
}

function broadcast(data) {
    if (!wss) return;

    for (const client of wss.clients) {
        send(client, data);
    }
}


// ============================================================
// BOT STATE
// ============================================================

function getBotPosition() {
    if (!bot || !isValidVec3(bot.entity?.position)) {
        return {
            x: 0,
            y: 0,
            z: 0
        };
    }

    return {
        x: safeNumber(bot.entity.position.x),
        y: safeNumber(bot.entity.position.y),
        z: safeNumber(bot.entity.position.z)
    };
}

function getBotVelocity() {
    if (!bot || !bot.entity?.velocity) {
        return {
            x: 0,
            y: 0,
            z: 0
        };
    }

    return {
        x: safeNumber(bot.entity.velocity.x),
        y: safeNumber(bot.entity.velocity.y),
        z: safeNumber(bot.entity.velocity.z)
    };
}


// ============================================================
// BLOCK DEBUG
// ============================================================

function debugNearbyBlocks() {

    if (!bot || !bot.entity?.position) {
        console.log(
            '[BLOCK DEBUG] Bot/entity not ready'
        );

        return;
    }

    const pos = bot.entity.position;

    console.log(
        '========================================'
    );

    console.log(
        '[BLOCK DEBUG]'
    );

    console.log(
        '[BLOCK DEBUG] Position:',
        pos.x,
        pos.y,
        pos.z
    );

    console.log(
        '[BLOCK DEBUG] Yaw:',
        bot.entity.yaw
    );

    const testPositions = [
        {
            name: 'DOWN',
            x: Math.floor(pos.x),
            y: Math.floor(pos.y - 1),
            z: Math.floor(pos.z)
        },
        {
            name: 'CURRENT',
            x: Math.floor(pos.x),
            y: Math.floor(pos.y),
            z: Math.floor(pos.z)
        },
        {
            name: 'UP',
            x: Math.floor(pos.x),
            y: Math.floor(pos.y + 1),
            z: Math.floor(pos.z)
        },
        {
            name: 'FRONT',
            x: Math.floor(
                pos.x -
                Math.sin(bot.entity.yaw)
            ),
            y: Math.floor(pos.y),
            z: Math.floor(
                pos.z +
                Math.cos(bot.entity.yaw)
            )
        }
    ];

    for (const p of testPositions) {

        try {

            const block = bot.blockAt(
                new Vec3(
                    p.x,
                    p.y,
                    p.z
                )
            );

            if (block) {

                console.log(
                    `[BLOCK DEBUG] ${p.name}:`,
                    `(${p.x}, ${p.y}, ${p.z})`,
                    '→',
                    block.name
                );

            } else {

                console.log(
                    `[BLOCK DEBUG] ${p.name}:`,
                    `(${p.x}, ${p.y}, ${p.z})`,
                    '→ NULL'
                );
            }

        } catch (error) {

            console.log(
                `[BLOCK DEBUG] ${p.name}:`,
                `(${p.x}, ${p.y}, ${p.z})`,
                '→ ERROR',
                error.message
            );
        }
    }

    console.log(
        '========================================'
    );
}


// ============================================================
// BLOCK HELPERS
// ============================================================

function getBlockName(x, y, z) {

    if (!bot) {
        return 'unknown';
    }

    try {

        const block = bot.blockAt(
            new Vec3(
                Math.floor(x),
                Math.floor(y),
                Math.floor(z)
            )
        );

        if (!block) {
            return 'unknown';
        }

        return block.name || 'unknown';

    } catch (_) {

        return 'unknown';
    }
}

function isAirBlock(x, y, z) {

    const name = getBlockName(
        x,
        y,
        z
    );

    return (
        name === 'air' ||
        name === 'cave_air' ||
        name === 'void_air'
    );
}

function isSolidBlock(x, y, z) {

    if (!bot) {
        return false;
    }

    try {

        const block = bot.blockAt(
            new Vec3(
                Math.floor(x),
                Math.floor(y),
                Math.floor(z)
            )
        );

        if (!block) {
            return false;
        }

        return (
            block.name !== 'air' &&
            block.name !== 'cave_air' &&
            block.name !== 'void_air' &&
            block.boundingBox !== 'empty'
        );

    } catch (_) {

        return false;
    }
}


// ============================================================
// FIND SAFE RESET POSITION
// ============================================================
//
// Minecraft 玩家高度約 1.8 block。
// 因此我們要求：
//
//   下方 = solid
//   腳部 = air
//   頭部 = air
//
// 避免把 RL_Bot 傳到牆壁 / 地板 / 山體裡。
// ============================================================

function blockAtSafe(x, y, z) {
    if (!bot) return null;
    try { return bot.blockAt(new Vec3(Math.floor(x), Math.floor(y), Math.floor(z))); }
    catch (_) { return null; }
}

function traversable(block) {
    return !!block && ['air', 'cave_air', 'void_air'].includes(block.name);
}

function safeStandingPosition(x, y, z) {
    const below = blockAtSafe(x, y - 1, z);
    const feet = blockAtSafe(x, y, z);
    const head = blockAtSafe(x, y + 1, z);
    if (!below || !feet || !head) return false; // unknown chunk is never "air"
    const unsafe = /lava|water|fire|magma|cactus|campfire|sweet_berry|powder_snow/.test(below.name);
    return !unsafe && below.boundingBox === 'block' && traversable(feet) && traversable(head);
}

function findSafeResetPosition(origin) {
    // Search around the origin, not at a single X/Z column.
    // Prefer coordinates near the configured starting position, favor a nearby walkable floor.
    let missing = 0, observed = 0;
    const x0 = Math.floor(origin.x), z0 = Math.floor(origin.z);
    const preferredY = Math.floor(origin.y);
    const candidates = [];
    for (let radius = 0; radius <= RESET_RADIUS; radius++) {
        for (let dx = -radius; dx <= radius; dx++) {
            for (let dz = -radius; dz <= radius; dz++) {
                if (Math.max(Math.abs(dx), Math.abs(dz)) !== radius) continue;
                const x = x0 + dx, z = z0 + dz;
                const ys = [];
                for (let d=0; d<=32; d++) {
                    if (preferredY+d <= RESET_SEARCH_MAX_Y) ys.push(preferredY+d);
                    if (d && preferredY-d >= RESET_SEARCH_MIN_Y) ys.push(preferredY-d);
                }
                for (const y of ys) {
                    const ground = blockAtSafe(x, y - 1, z);
                    if (!ground) { missing++; continue; }
                    observed++;
                    if (!safeStandingPosition(x, y, z)) continue;
                    const score = radius * 10 + Math.abs(y - preferredY);
                    candidates.push({x:x + 0.5, y, z:z + 0.5, score});
                    break; // Closest valid floor in this X/Z column.
                }
            }
        }
        if (candidates.length) break;
    }
    candidates.sort((a,b)=>a.score-b.score);
    console.log('[RESET] Terrain scan:', {observed, missing, candidates:candidates.length});
    return candidates.length ? candidates[0] : null;
}

async function waitForLocalChunks(position, timeout=RESET_CHUNK_WAIT_MS) {
    const start=Date.now();
    while (Date.now()-start < timeout) {
        // Check several blocks at the intended coordinates, NOT bot's current coordinates.
        const y=Math.floor(position.y);
        if (blockAtSafe(position.x,y,position.z) || blockAtSafe(position.x,y-1,position.z)) return true;
        await sleep(150);
    }
    return false;
}

// ============================================================
// WAIT FOR POSITION STABLE
// ============================================================

async function waitForPositionStable(
    expectedPosition,
    timeout = 5000
) {

    const start = Date.now();

    let stableCount = 0;

    while (
        Date.now() - start < timeout
    ) {

        if (
            !bot ||
            !bot.entity ||
            !isValidVec3(
                bot.entity.position
            )
        ) {
            stableCount = 0;

            await sleep(100);

            continue;
        }

        const pos = bot.entity.position;

        const dx =
            Math.abs(
                pos.x -
                expectedPosition.x
            );

        const dy =
            Math.abs(
                pos.y -
                expectedPosition.y
            );

        const dz =
            Math.abs(
                pos.z -
                expectedPosition.z
            );

        if (
            dx < 0.15 &&
            dy < 0.15 &&
            dz < 0.15
        ) {

            stableCount++;

            if (
                stableCount >=
                RESET_STABLE_CHECKS
            ) {

                return true;
            }

        } else {

            stableCount = 0;
        }

        await sleep(100);
    }

    return false;
}


// ============================================================
// TELEPORT TO RESET POSITION
// ============================================================

async function teleportToResetPosition(
    position
) {

    if (!bot) {
        return false;
    }

    console.log(
        '[RESET] Teleporting bot to:',
        position
    );

    try {

        bot.chat(
            `/tp ${BOT_USERNAME} ${position.x} ${position.y} ${position.z}`
        );

    } catch (err) {

        console.error(
            '[RESET] TP command failed:',
            err.message
        );

        return false;
    }

    await sleep(
        RESET_WAIT_AFTER_TP_MS
    );

    const stable =
        await waitForPositionStable(
            position,
            5000
        );

    if (!stable) {

        console.log(
            '[RESET] TP position did not become stable'
        );

        // 某些伺服器不一定馬上同步，
        // 再等待一次。
        await sleep(500);

    }

    if (
        bot &&
        bot.entity &&
        isValidVec3(
            bot.entity.position
        )
    ) {

        console.log(
            '[RESET] Actual position:',
            getBotPosition()
        );
    }

    return stable;
}


// ============================================================
// NEARBY BLOCKS
// ============================================================

function getNearbyBlocks() {

    const result = {
        front: [],
        back: [],
        left: [],
        right: [],
        up: 'unknown',
        down: 'unknown'
    };

    if (
        !bot ||
        !bot.entity?.position
    ) {
        return result;
    }

    const pos =
        bot.entity.position;

    const yaw =
        safeNumber(
            bot.entity.yaw
        );

    // ========================================================
    // 方向向量
    // ========================================================

    const frontX =
        -Math.sin(yaw);

    const frontZ =
        Math.cos(yaw);

    const leftX =
        -frontZ;

    const leftZ =
        frontX;

    const directions = {

        front: [
            frontX,
            frontZ
        ],

        back: [
            -frontX,
            -frontZ
        ],

        left: [
            leftX,
            leftZ
        ],

        right: [
            -leftX,
            -leftZ
        ]
    };

    // ========================================================
    // 掃描距離
    // ========================================================

    const SCAN_DISTANCE = 5;

    // ========================================================
    // 前後左右
    // ========================================================

    for (
        const [
            direction,
            [dx, dz]
        ]
        of Object.entries(directions)
    ) {

        for (
            let distance = 1;
            distance <= SCAN_DISTANCE;
            distance++
        ) {

            try {

                const block =
                    bot.blockAt(
                        new Vec3(
                            Math.floor(
                                pos.x +
                                dx * distance
                            ),
                            Math.floor(
                                pos.y
                            ),
                            Math.floor(
                                pos.z +
                                dz * distance
                            )
                        )
                    );

                result[
                    direction
                ].push({
                    distance,
                    name:
                        block
                            ? block.name
                            : 'unknown'
                });

            } catch (_) {

                result[
                    direction
                ].push({
                    distance,
                    name: 'unknown'
                });
            }
        }
    }

    // ========================================================
    // UP
    // ========================================================

    try {

        const up =
            bot.blockAt(
                new Vec3(
                    Math.floor(pos.x),
                    Math.floor(pos.y + 1),
                    Math.floor(pos.z)
                )
            );

        result.up =
            up
                ? up.name
                : 'unknown';

    } catch (_) {

        result.up = 'unknown';
    }

    // ========================================================
    // DOWN
    // ========================================================

    try {

        const down =
            bot.blockAt(
                new Vec3(
                    Math.floor(pos.x),
                    Math.floor(pos.y - 1),
                    Math.floor(pos.z)
                )
            );

        result.down =
            down
                ? down.name
                : 'unknown';

    } catch (_) {

        result.down = 'unknown';
    }

    return result;
}


// ============================================================
// INVENTORY
// ============================================================

const INVENTORY_KEYS = [
    'dirt',
    'cobblestone',
    'stone',
    'oak_log',
    'birch_log',
    'spruce_log',
    'oak_planks',
    'birch_planks',
    'spruce_planks',
    'stick',
    'bread',
    'apple'
];

function getInventory() {

    const inventory = {};

    for (
        const key
        of INVENTORY_KEYS
    ) {

        inventory[key] = 0;
    }

    if (
        !bot ||
        !bot.inventory
    ) {
        return inventory;
    }

    try {

        for (
            const item
            of bot.inventory.items()
        ) {

            if (
                Object.prototype.hasOwnProperty.call(
                    inventory,
                    item.name
                )
            ) {

                inventory[item.name] +=
                    item.count;
            }
        }

    } catch (_) {}

    return inventory;
}


// ============================================================
// OBSERVATION
// ============================================================

function getObservation() {

    const position =
        getBotPosition();

    const velocity =
        getBotVelocity();

    const health =
        bot
            ? safeNumber(
                bot.health,
                0
            )
            : 0;

    const food =
        bot
            ? safeNumber(
                bot.food,
                0
            )
            : 0;

    const isAlive =
        !!(
            bot &&
            bot.entity &&
            health > 0
        );

    const onGround =
        !!(
            bot &&
            bot.entity &&
            bot.entity.onGround
        );

    const yaw =
        bot
            ? safeNumber(
                bot.entity?.yaw
            )
            : 0;

    const pitch =
        bot
            ? safeNumber(
                bot.entity?.pitch
            )
            : 0;

    return {

        type: 'observation',

        position,

        velocity,

        health,

        food,

        isAlive,

        onGround,

        yaw,

        pitch,

        blocks:
            getNearbyBlocks(),

        inventory:
            getInventory(),

        last_action:
            [...lastAction],

        action_count:
            actionCount,

        position_valid:
            isValidVec3(position),

        velocity_valid:
            isValidVec3(velocity)
    };
}

function sendObservation(ws) {

    send(ws, {
        type: 'observation',
        observation:
            getObservation()
    });
}


// ============================================================
// MOVEMENT
// ============================================================

function stopMovement() {

    if (!bot) {
        return;
    }

    try {

        bot.setControlState(
            'forward',
            false
        );

        bot.setControlState(
            'back',
            false
        );

        bot.setControlState(
            'left',
            false
        );

        bot.setControlState(
            'right',
            false
        );

        bot.setControlState(
            'jump',
            false
        );

        bot.setControlState(
            'sprint',
            false
        );

        bot.setControlState(
            'sneak',
            false
        );

        if (bot.targetDigBlock) {

            bot.stopDigging();
        }

    } catch (_) {}
}

function applyMovementAction(action) {

    if (!bot) {
        return;
    }

    stopMovement();

    const move =
        action[0];

    const strafe =
        action[1];

    const jump =
        action[2];

    const sprint =
        action[3];

    if (move === 1) {

        bot.setControlState(
            'forward',
            true
        );

    } else if (move === 2) {

        bot.setControlState(
            'back',
            true
        );
    }

    if (strafe === 1) {

        bot.setControlState(
            'left',
            true
        );

    } else if (strafe === 2) {

        bot.setControlState(
            'right',
            true
        );
    }

    if (jump === 1) {

        bot.setControlState(
            'jump',
            true
        );
    }

    if (sprint === 1) {

        bot.setControlState(
            'sprint',
            true
        );
    }
}


// ============================================================
// CAMERA
// ============================================================

async function applyCameraAction(action) {

    if (
        !bot ||
        !bot.entity
    ) {
        return;
    }

    const lookX =
        action[4];

    const lookY =
        action[5];

    let yaw =
        safeNumber(
            bot.entity.yaw
        );

    let pitch =
        safeNumber(
            bot.entity.pitch
        );

    if (lookX === 1) {

        yaw -=
            LOOK_YAW_STEP;

    } else if (lookX === 2) {

        yaw +=
            LOOK_YAW_STEP;
    }

    if (lookY === 1) {

        pitch -=
            LOOK_PITCH_STEP;

    } else if (lookY === 2) {

        pitch +=
            LOOK_PITCH_STEP;
    }

    const maxPitch =
        Math.PI / 2 - 0.01;

    pitch =
        Math.max(
            -maxPitch,
            Math.min(
                maxPitch,
                pitch
            )
        );

    try {

        await bot.look(
            yaw,
            pitch,
            true
        );

    } catch (_) {}
}


// ============================================================
// FRONT DIRECTION
// ============================================================

function getFrontDirection() {

    if (
        !bot ||
        !bot.entity
    ) {

        return {
            x: 0,
            z: 1
        };
    }

    const yaw =
        safeNumber(
            bot.entity.yaw
        );

    return {
        x:
            -Math.sin(yaw),
        z:
            Math.cos(yaw)
    };
}


// ============================================================
// DIG
// ============================================================

async function digFront() {

    if (
        !bot ||
        !bot.entity
    ) {
        return false;
    }

    const pos =
        bot.entity.position;

    const dir =
        getFrontDirection();

    const candidates = [

        new Vec3(
            Math.floor(
                pos.x + dir.x
            ),
            Math.floor(
                pos.y
            ),
            Math.floor(
                pos.z + dir.z
            )
        ),

        new Vec3(
            Math.floor(
                pos.x + dir.x
            ),
            Math.floor(
                pos.y + 1
            ),
            Math.floor(
                pos.z + dir.z
            )
        ),

        new Vec3(
            Math.floor(
                pos.x + dir.x
            ),
            Math.floor(
                pos.y - 1
            ),
            Math.floor(
                pos.z + dir.z
            )
        )
    ];

    for (
        const position
        of candidates
    ) {

        try {

            const target =
                bot.blockAt(
                    position
                );

            if (!target) {
                continue;
            }

            if (
                target.name === 'air' ||
                target.boundingBox === 'empty'
            ) {
                continue;
            }

            const oldYaw =
                bot.entity.yaw;

            const oldPitch =
                bot.entity.pitch;

            try {

                await bot.lookAt(
                    target.position.offset(
                        0.5,
                        0.5,
                        0.5
                    ),
                    true
                );

                await bot.dig(
                    target,
                    true
                );

                try {

                    await bot.look(
                        oldYaw,
                        oldPitch,
                        true
                    );

                } catch (_) {}

                return true;

            } catch (_) {

                return false;
            }

        } catch (_) {}
    }

    return false;
}


// ============================================================
// PLACE
// ============================================================

function findPlaceableItem() {

    if (
        !bot ||
        !bot.inventory
    ) {
        return null;
    }

    const names = [
        'dirt',
        'cobblestone',
        'stone',
        'oak_planks',
        'birch_planks',
        'spruce_planks'
    ];

    for (
        const name
        of names
    ) {

        const item =
            bot.inventory
                .items()
                .find(
                    x =>
                        x.name === name
                );

        if (item) {
            return item;
        }
    }

    return null;
}

async function placeFront() {

    if (
        !bot ||
        !bot.entity
    ) {
        return false;
    }

    const item =
        findPlaceableItem();

    if (!item) {
        return false;
    }

    const pos =
        bot.entity.position;

    const dir =
        getFrontDirection();

    const candidates = [

        new Vec3(
            Math.floor(
                pos.x + dir.x
            ),
            Math.floor(
                pos.y
            ),
            Math.floor(
                pos.z + dir.z
            )
        ),

        new Vec3(
            Math.floor(
                pos.x + dir.x
            ),
            Math.floor(
                pos.y - 1
            ),
            Math.floor(
                pos.z + dir.z
            )
        )
    ];

    for (
        const position
        of candidates
    ) {

        try {

            const reference =
                bot.blockAt(
                    position
                );

            if (!reference) {
                continue;
            }

            if (
                reference.name === 'air' ||
                reference.boundingBox === 'empty'
            ) {
                continue;
            }

            try {

                await bot.equip(
                    item,
                    'hand'
                );

                await bot.placeBlock(
                    reference,
                    new Vec3(
                        0,
                        1,
                        0
                    )
                );

                return true;

            } catch (_) {

                return false;
            }

        } catch (_) {}
    }

    return false;
}


// ============================================================
// CRAFT
// ============================================================

async function craftAny() {

    if (
        !bot ||
        !bot.registry
    ) {
        return false;
    }

    const recipeNames = [
        'oak_planks',
        'birch_planks',
        'spruce_planks',
        'stick'
    ];

    for (
        const name
        of recipeNames
    ) {

        try {

            const item =
                bot.registry
                    .itemsByName[name];

            if (!item) {
                continue;
            }

            const recipes =
                bot.recipesFor(
                    item.id,
                    null,
                    1,
                    null
                );

            if (
                !recipes ||
                recipes.length === 0
            ) {
                continue;
            }

            await bot.craft(
                recipes[0],
                1,
                null
            );

            return true;

        } catch (_) {}
    }

    return false;
}


// ============================================================
// ACTION NORMALIZATION
// ============================================================

function normalizeAction(action) {

    if (!Array.isArray(action)) {
        return null;
    }

    if (
        action.length !==
        ACTION_SHAPE.length
    ) {
        return null;
    }

    const result = [];

    for (
        let i = 0;
        i < ACTION_SHAPE.length;
        i++
    ) {

        const value =
            Number(action[i]);

        if (
            !Number.isInteger(value)
        ) {
            return null;
        }

        if (
            value < 0 ||
            value >= ACTION_SHAPE[i]
        ) {
            return null;
        }

        result.push(value);
    }

    return result;
}


// ============================================================
// ACTION NAME
// ============================================================

function actionToString(action) {

    const names = [];

    if (action[0] === 1) {
        names.push('FORWARD');

    } else if (action[0] === 2) {
        names.push('BACKWARD');
    }

    if (action[1] === 1) {
        names.push('STRAFE_LEFT');

    } else if (action[1] === 2) {
        names.push('STRAFE_RIGHT');
    }

    if (action[2] === 1) {
        names.push('JUMP');
    }

    if (action[3] === 1) {
        names.push('SPRINT');
    }

    if (action[4] === 1) {
        names.push('LOOK_LEFT');

    } else if (action[4] === 2) {
        names.push('LOOK_RIGHT');
    }

    if (action[5] === 1) {
        names.push('LOOK_UP');

    } else if (action[5] === 2) {
        names.push('LOOK_DOWN');
    }

    if (action[6] === 1) {
        names.push('DIG');

    } else if (action[6] === 2) {
        names.push('PLACE');

    } else if (action[6] === 3) {
        names.push('CRAFT');
    }

    return names.length
        ? names.join(' + ')
        : 'NONE';
}


// ============================================================
// EXECUTE ACTION
// ============================================================

async function executeAction(action, ws, stepId = null) {

    if (!botReady || !bot || stateInvalid || isResetting) {

        send(ws, {
            type: "action_result",
            success: false,
            reason: "bot_not_ready"
        });

        return;
    }

    if (actionExecuting) {

        send(ws, {
            type: "action_result",
            success: false,
            reason: "action_busy"
        });

        return;
    }

    const normalized = normalizeAction(action);

    if (!normalized) {

        send(ws, {
            type: "action_result",
            success: false,
            reason: "invalid_action"
        });

        return;
    }

    actionExecuting = true;

    const beforePosition = getBotPosition();

    let interactionSuccess = true;
    let interactionType = "none";

    try {

        applyMovementAction(normalized);

        await applyCameraAction(normalized);

        async function runWithTimeout(fn, ms = 3000) {

            let timer;

            try {

                return await Promise.race([

                    fn(),

                    new Promise(resolve => {

                        timer = setTimeout(
                            () => resolve(false),
                            ms
                        );

                    })

                ]);

            } finally {

                clearTimeout(timer);

            }

        }

        if (normalized[6] === 1) {

            interactionType = "dig";

            interactionSuccess = await runWithTimeout(async () => {

                const ok = await digFront();

                return ok;

            });

            if (bot.targetDigBlock) {

                try {
                    bot.stopDigging();
                } catch (_) {}

            }

        }

        if (normalized[6] === 2) {

            interactionType = "place";

            interactionSuccess = await runWithTimeout(
                () => placeFront()
            );

        }

        if (normalized[6] === 3) {

            interactionType = "craft";

            interactionSuccess = await runWithTimeout(
                () => craftAny()
            );

        }

        await sleep(ACTION_DURATION_MS);

    } catch (err) {

        interactionSuccess = false;

        console.error("[ACTION]", err.message);

    } finally {

        stopMovement();

        // Keep lock until the matching image has been captured.

    }

    const afterPosition = getBotPosition();

    const distance = vectorDistance(
        beforePosition,
        afterPosition
    );

    actionCount++;

    lastAction = [...normalized];

    // Atomic transition: every observation and image refers to this completed action.
    // Never substitute a frame from an earlier step if screenshot capture fails.
    const observation = getObservation();
    const image = await captureScreenshot();

    actionExecuting = false;
    send(ws, {
        type: 'step_result',
        step_id: stepId,
        success: image !== null,
        reason: image === null ? 'frame_unavailable' : null,
        action_result: {
            success: interactionSuccess,
            interaction: interactionType,
            distance,
            action: normalized,
            action_name: actionToString(normalized),
            action_count: actionCount
        },
        observation,
        frame: image === null ? null : {
            image,
            width: SCREENSHOT_WIDTH,
            height: SCREENSHOT_HEIGHT,
            format: 'jpeg',
            timestamp: Date.now()
        }
    });

}


// ============================================================
// INVALID STATE
// ============================================================

function handleInvalidState() {

    if (!bot) {
        return;
    }

    const pos =
        bot.entity?.position;

    if (!isValidVec3(pos)) {

        stateInvalid = true;

        stopMovement();

        return;
    }

    if (
        !Number.isFinite(
            bot.entity.velocity.x
        ) ||
        !Number.isFinite(
            bot.entity.velocity.y
        ) ||
        !Number.isFinite(
            bot.entity.velocity.z
        )
    ) {

        stateInvalid = true;

        stopMovement();

        return;
    }

    stateInvalid = false;
}


// ============================================================
// HEALTH / READY
// ============================================================

async function waitForPositiveHealth(
    timeout = 10000
) {

    const start =
        Date.now();

    while (
        Date.now() - start <
        timeout
    ) {

        if (
            bot &&
            Number.isFinite(
                bot.health
            ) &&
            bot.health > 0
        ) {

            return true;
        }

        await sleep(100);
    }

    return false;
}

async function waitForBotReady(
    timeout = 10000
) {

    const start =
        Date.now();

    while (
        Date.now() - start <
        timeout
    ) {

        if (
            botReady &&
            bot &&
            bot.entity &&
            bot.health > 0
        ) {

            return true;
        }

        await sleep(100);
    }

    return false;
}


// ============================================================
// VIEWER
// ============================================================

function startViewer() {

    if (!bot) {
        return;
    }

    if (viewerStarted) {
        return;
    }

    if (!viewer) {

        console.log(
            '[VIEWER] prismarine-viewer unavailable'
        );

        return;
    }

    try {

        viewer(bot, {
            port: VIEWER_PORT,
            firstPerson: true,
            viewDistance: 6
        });

        viewerStarted = true;

        console.log(
            `[VIEWER] Started on port ${VIEWER_PORT}`
        );

    } catch (err) {

        console.error(
            '[VIEWER] Start failed:',
            err.message
        );
    }
}


// ============================================================
// SCREENSHOT
// ============================================================

async function initScreenshotBrowser() {

    if (!puppeteer) {

        console.log(
            '[SCREENSHOT] puppeteer unavailable'
        );

        return false;
    }

    try {

        console.log(
            '[SCREENSHOT] Starting browser...'
        );

        browser =
            await puppeteer.launch({

                headless: true,

                args: [
                    '--no-sandbox',
                    '--disable-setuid-sandbox',
                    '--disable-dev-shm-usage',
                    '--enable-webgl',
                    '--use-gl=angle',
                    '--use-angle=swiftshader',
                    '--enable-unsafe-swiftshader'
                ]
            });

        browserPage =
            await browser.newPage();

        await browserPage.setViewport({

            width:
                SCREENSHOT_WIDTH,

            height:
                SCREENSHOT_HEIGHT,

            deviceScaleFactor: 1
        });

        console.log(
            '[SCREENSHOT] Opening viewer...'
        );

        await browserPage.goto(
            `http://127.0.0.1:${VIEWER_PORT}`,
            {
                waitUntil:
                    'domcontentloaded',
                timeout: 10000
            }
        );

        await sleep(3000);

        const graphics = await browserPage.evaluate(() => ({
            title: document.title,
            canvases: document.querySelectorAll('canvas').length,
            bodySize: document.body ? document.body.innerText.length : -1
        }));
        console.log('[SCREENSHOT] Viewer page diagnostics:', graphics);
        if (graphics.canvases === 0) {
            throw new Error('Viewer has no canvas: check http://localhost:' + VIEWER_PORT);
        }

        console.log(
            '[SCREENSHOT] Browser connected'
        );

        return true;

    } catch (error) {

        console.error(
            '[SCREENSHOT] Init failed:',
            error.message
        );

        if (browser) {

            try {
                await browser.close();
            } catch (_) {}
        }

        browser = null;
        browserPage = null;

        return false;
    }
}

async function captureScreenshot() {

    if (!viewerStarted) {
        return null;
    }

    if (!browserPage) {

        const ok =
            await initScreenshotBrowser();

        if (!ok) {
            return null;
        }
    }

    try {

        const buffer =
            await browserPage.screenshot({
                type: 'jpeg',
                quality: 70
            });

        return buffer.toString(
            'base64'
        );

    } catch (err) {

        console.error(
            '[SCREENSHOT] Capture failed:',
            err.message
        );

        browserPage = null;

        return null;
    }
}

async function sendScreenshot(ws) {

    const image =
        await captureScreenshot();

    if (!image) {

        send(ws, {
            type: 'frame',
            success: false
        });

        return;
    }

    send(ws, {

        type: 'frame',

        success: true,

        timestamp:
            Date.now(),

        width:
            SCREENSHOT_WIDTH,

        height:
            SCREENSHOT_HEIGHT,

        format:
            'jpeg',

        image
    });
}


// ============================================================
// RESET
// ============================================================
//
// 重要修改：
//
// 舊版：
//   /spawnpoint
//   /kill
//   entity.position.set(-136.5, 60, -107.5)
//
// 問題：
//   (x=-136.5, y=60, z=-107.5)
//   很可能位於 terrain 內部。
//   Bot 會持續 suffocation / damage。
//
// 新版：
//   1. 找安全 Y
//   2. 設定 spawnpoint
//   3. kill
//   4. 等待 respawn
//   5. /tp 到安全位置
//   6. 等待位置穩定
//   7. 檢查腳下/頭部
// ============================================================

async function resetBot(ws) {
    if (!bot || !bot.entity) {
        send(ws, {type:'reset_complete',success:false,reason:'bot_not_ready'});
        return;
    }
    if (isResetting || actionExecuting) {
        send(ws, {type:'reset_complete',success:false,reason:'reset_busy'});
        return;
    }
    isResetting=true;
    botReady=false;
    try {
        stopMovement();
        console.log('[RESET] Beginning:', RESET_MODE);
        const origin = RESET_MODE === 'target'
            ? RESET_POSITION
            : (initialSpawnPosition || getBotPosition());
        if (!isValidVec3(origin)) throw new Error('invalid_reset_origin');

        // If target not loaded, first move the entity high above target so the server loads that chunk.
        // This needs permission to use /tp; never hide a failed teleport.
        if (RESET_MODE === 'target' && !(await waitForLocalChunks(origin, 1200))) {
            const probe={x:origin.x,y:Math.max(110,origin.y+20),z:origin.z};
            bot.chat(`/tp ${BOT_USERNAME} ${probe.x} ${probe.y} ${probe.z}`);
            await sleep(450);
            if (Math.abs(getBotPosition().x-probe.x)>2 || Math.abs(getBotPosition().z-probe.z)>2)
                throw new Error('target_chunk_unloaded_and_probe_tp_failed_check_op');
            if (!(await waitForLocalChunks(origin))) throw new Error('target_chunk_not_loaded');
        } else if (!(await waitForLocalChunks(origin))) {
            throw new Error('spawn_chunk_not_loaded');
        }

        const safe=findSafeResetPosition(origin);
        if (!safe) throw new Error('no_walkable_surface_in_loaded_area');
        console.log('[RESET] Selected:',safe);
        const tpOK=await teleportToResetPosition(safe);
        if (!tpOK) throw new Error('teleport_failed_or_unstable_check_op');
        stopMovement();
        if (!safeStandingPosition(safe.x,safe.y,safe.z)) throw new Error('unsafe_after_teleport');

        // Clear inventory and restore stats without killing the Bot.
        // Commands require OP permission on the server.
        bot.chat(`/clear ${BOT_USERNAME}`);
        bot.chat(`/effect give ${BOT_USERNAME} minecraft:instant_health 1 10 true`);
        bot.chat(`/effect give ${BOT_USERNAME} minecraft:saturation 1 10 true`);
        await sleep(650);
        if (!bot.entity || !isValidVec3(bot.entity.position) || !(bot.health > 0))
            throw new Error('bot_not_alive_after_reset');
        if (bot.health < 19.9 || bot.food < 19.9)
            throw new Error(`stats_not_restored_health_${bot.health}_food_${bot.food}_check_op`);
        if (bot.inventory.items().length !== 0)
            throw new Error('inventory_not_cleared_check_op');

        actionCount=0;
        lastAction=[0,0,0,0,0,0,0];
        stateInvalid=false;
        const observation=getObservation();
        const image=await captureScreenshot();
        if (!image) throw new Error('reset_frame_unavailable_check_viewer');
        botReady=true;
        send(ws,{type:'reset_complete',success:true,observation,frame:{image,width:SCREENSHOT_WIDTH,height:SCREENSHOT_HEIGHT,format:'jpeg',timestamp:Date.now()}});
        console.log('[RESET] Complete:',getBotPosition());
    } catch (err) {
        console.error('[RESET] Failed:',err.message);
        send(ws,{type:'reset_complete',success:false,reason:err.message});
    } finally { isResetting=false; }
}

// ============================================================
// DEATH / RESPAWN
// ============================================================

function requestRespawn() {

    if (!bot) {
        return;
    }

    if (deathRespawnTimer) {

        clearTimeout(
            deathRespawnTimer
        );
    }

    deathRespawnTimer =
        setTimeout(
            () => {

                if (!bot) {
                    return;
                }

                try {

                    bot._client.write(
                        'client_command',
                        {
                            actionId: 0
                        }
                    );

                } catch (err) {

                    console.error(
                        '[RESPAWN]',
                        err.message
                    );
                }

            },
            500
        );
}


// ============================================================
// CREATE BOT
// ============================================================

function createBotInstance() {

    if (shuttingDown) {
        return;
    }

    console.log(
        '[MC] Creating bot...'
    );

    bot =
        mineflayer.createBot({

            host:
                MC_HOST,

            port:
                MC_PORT,

            username:
                BOT_USERNAME,

            version:
                MC_VERSION,

            auth:
                'offline'
        });

    botReady = false;
    connectionEnded = false;
    viewerStarted = false;

    bot.once(
        'login',
        () => {

            console.log(
                '[MC] Login successful'
            );
        }
    );

    bot.once(
        'spawn',
        async () => {

            console.log(
                '[MC] Spawned'
            );

            firstSpawnDone = true;
            isRespawningAfterDeath = false;

            await sleep(500);

            botReady = true;
            stateInvalid = false;
            if (!initialSpawnPosition && isValidVec3(bot.entity?.position)) {
                initialSpawnPosition = {...getBotPosition()};
                console.log('[RESET] Initial spawn anchor:', initialSpawnPosition);
            }

            setTimeout(
                () => {

                    startViewer();

                    debugNearbyBlocks();

                },
                3000
            );

            setTimeout(
                () => {

                    initScreenshotBrowser();

                },
                3000
            );

            broadcast({

                type:
                    'bot_ready',

                observation:
                    getObservation()
            });
        }
    );

    bot.on(
        'death',
        () => {

            console.log(
                '[MC] Bot died'
            );

            botReady = false;

            isRespawningAfterDeath = true;

            stopMovement();

            requestRespawn();

            broadcast({
                type: 'death'
            });
        }
    );

    bot.on(
        'kicked',
        reason => {

            console.log(
                '[MC] Kicked:',
                reason
            );

            botReady = false;
        }
    );

    bot.on(
        'error',
        err => {

            console.error(
                '[MC] Error:',
                err.message
            );
        }
    );

    bot.on(
        'end',
        reason => {

            console.log(
                '[MC] Connection ended:',
                reason
            );

            botReady = false;

            connectionEnded = true;

            if (browser) {

                browser.close()
                    .catch(() => {});
            }

            browser = null;
            browserPage = null;

            viewerStarted = false;

            if (
                !shuttingDown &&
                !reconnectTimer
            ) {

                reconnectTimer =
                    setTimeout(
                        () => {

                            reconnectTimer =
                                null;

                            createBotInstance();

                        },
                        2000
                    );
            }
        }
    );

    bot.on(
        'physicsTick',
        () => {

            try {

                if (
                    bot.entity &&
                    (
                        !Number.isFinite(
                            bot.entity.position.x
                        ) ||
                        !Number.isFinite(
                            bot.entity.position.y
                        ) ||
                        !Number.isFinite(
                            bot.entity.position.z
                        )
                    )
                ) {

                    handleInvalidState();
                }

            } catch (_) {}
        }
    );
}


// ============================================================
// STATE MONITOR
// ============================================================

setInterval(
    () => {

        if (!bot) {
            return;
        }

        try {

            handleInvalidState();

        } catch (_) {}

    },
    1000
);


// ============================================================
// WEBSOCKET SERVER
// ============================================================

wss =
    new WebSocket.Server({
        port: WS_PORT
    });

wss.on(
    'listening',
    () => {

        console.log(
            `[WS] Server listening on ws://localhost:${WS_PORT}`
        );
    }
);

wss.on(
    'connection',
    ws => {

        console.log(
            '[WS] Python connected'
        );

        send(ws, {

            type:
                'connected',

            action_shape:
                ACTION_SHAPE,

            observation:
                getObservation()
        });

        ws.on(
            'message',
            async raw => {

                try {

                    const message =
                        JSON.parse(
                            raw.toString()
                        );

                    if (
                        message.type ===
                        'ping'
                    ) {

                        send(ws, {
                            type: 'pong'
                        });

                        return;
                    }

                    if (
                        message.type ===
                        'get_observation'
                    ) {

                        sendObservation(ws);

                        return;
                    }

                    if (
                        message.type ===
                        'get_frame'
                    ) {

                        await sendScreenshot(ws);

                        return;
                    }

                    if (
                        message.type ===
                        'reset'
                    ) {

                        await resetBot(ws);

                        return;
                    }

                    if (
                        message.type ===
                        'action'
                    ) {

                        await executeAction(
                            message.action,
                            ws,
                            Number.isSafeInteger(message.step_id) ? message.step_id : null
                        );

                        return;
                    }

                    send(ws, {

                        type:
                            'error',

                        message:
                            'unknown_message_type'
                    });

                } catch (err) {

                    console.error(
                        '[WS] Message error:',
                        err.message
                    );

                    send(ws, {

                        type:
                            'error',

                        message:
                            err.message
                    });
                }
            }
        );

        ws.on(
            'close',
            () => {

                console.log(
                    '[WS] Python disconnected'
                );
            }
        );
    }
);


// ============================================================
// SHUTDOWN
// ============================================================

async function shutdown() {

    if (shuttingDown) {
        return;
    }

    shuttingDown = true;

    console.log(
        '[SYSTEM] Shutting down...'
    );

    stopMovement();

    if (reconnectTimer) {

        clearTimeout(
            reconnectTimer
        );
    }

    if (deathRespawnTimer) {

        clearTimeout(
            deathRespawnTimer
        );
    }

    if (browser) {

        try {

            await browser.close();

        } catch (_) {}
    }

    if (wss) {

        try {

            wss.close();

        } catch (_) {}
    }

    if (bot) {

        try {

            bot.quit();

        } catch (_) {}
    }

    process.exit(0);
}

process.on(
    'SIGINT',
    shutdown
);

process.on(
    'SIGTERM',
    shutdown
);


// ============================================================
// START
// ============================================================

console.log(
    '========================================'
);

console.log(
    'Minecraft RL Bot'
);

console.log(
    '========================================'
);

console.log(
    `MC: ${MC_HOST}:${MC_PORT}`
);

console.log(
    `Version: ${MC_VERSION}`
);

console.log(
    `WS: ws://localhost:${WS_PORT}`
);

console.log(
    `Viewer: http://localhost:${VIEWER_PORT}`
);

console.log(
    `Action: MultiDiscrete(${ACTION_SHAPE.join(', ')})`
);

console.log(
    '========================================'
);

createBotInstance();
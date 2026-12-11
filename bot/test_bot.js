const mineflayer = require('mineflayer');

const bot = mineflayer.createBot({
    host: '172.20.48.1',
    port: 25565,
    username: 'RL_Bot_MOVE_TEST',
    version: '1.16.5',

});

bot.once('spawn', async () => {
    console.log('========================================');
    console.log('PHYSICS OFF - MOVEMENT TEST');
    console.log('========================================');

    console.log('Start position:', bot.entity.position);

    // 等待一下，確定完全登入
    await sleep(2000);

    console.log('');
    console.log('[TEST 1] Forward 5 seconds');

    bot.setControlState('forward', true);

    await sleep(5000);

    bot.setControlState('forward', false);

    console.log('[TEST 1] Stop');
    console.log('Position after forward:', bot.entity.position);

    await sleep(2000);

    console.log('');
    console.log('[TEST 2] Right 3 seconds');

    bot.setControlState('right', true);

    await sleep(3000);

    bot.setControlState('right', false);

    console.log('[TEST 2] Stop');
    console.log('Position after right:', bot.entity.position);

    await sleep(2000);

    console.log('');
    console.log('[TEST 3] Forward + jump');

    bot.setControlState('forward', true);
    bot.setControlState('jump', true);

    await sleep(1000);

    bot.setControlState('jump', false);

    await sleep(2000);

    bot.setControlState('forward', false);

    console.log('[TEST 3] Stop');
    console.log('Final position:', bot.entity.position);

    await sleep(3000);

    console.log('');
    console.log('[TEST] Complete.');
    bot.quit();
});

bot.on('move', () => {
    if (!bot.entity) return;

    console.log(
        '[MOVE]',
        `x=${bot.entity.position.x.toFixed(3)}`,
        `y=${bot.entity.position.y.toFixed(3)}`,
        `z=${bot.entity.position.z.toFixed(3)}`
    );
});

bot.on('health', () => {
    console.log(
        '[HEALTH]',
        bot.health,
        'food=',
        bot.food
    );
});

bot.on('kicked', reason => {
    console.error('');
    console.error('========================================');
    console.error('KICKED');
    console.error(reason);
    console.error('========================================');
});

bot.on('error', error => {
    console.error('[ERROR]', error);
});

bot.on('end', () => {
    console.log('[END] disconnected');
});

function sleep(ms) {
    return new Promise(resolve => setTimeout(resolve, ms));
}
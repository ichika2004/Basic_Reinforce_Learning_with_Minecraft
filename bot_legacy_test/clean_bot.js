const mineflayer = require('mineflayer')

const bot = mineflayer.createBot({
  host: '172.20.48.1',
  port: 25565,
  username: 'CleanBot',
  version: '1.16.5'
})

bot.once('spawn', () => {
  console.log('=================================')
  console.log('BOT SPAWNED')
  console.log('=================================')

  console.log('position:', bot.entity.position)
  console.log('velocity:', bot.entity.velocity)
  console.log('yaw:', bot.entity.yaw)
  console.log('pitch:', bot.entity.pitch)
  console.log('health:', bot.health)
})

bot.on('move', () => {
  const p = bot.entity.position
  const v = bot.entity.velocity

  if (
    !Number.isFinite(p.x) ||
    !Number.isFinite(p.y) ||
    !Number.isFinite(p.z) ||
    !Number.isFinite(v.x) ||
    !Number.isFinite(v.y) ||
    !Number.isFinite(v.z)
  ) {
    console.log('\n=================================')
    console.log('!!! INVALID STATE !!!')
    console.log('=================================')
    console.log('position:', p)
    console.log('velocity:', v)
    console.log('health:', bot.health)
    console.log('yaw:', bot.entity.yaw)
    console.log('pitch:', bot.entity.pitch)
  }
})

bot.on('health', () => {
  console.log('\n========== HEALTH ==========')
  console.log('health:', bot.health)
  console.log('position:', bot.entity.position)
  console.log('velocity:', bot.entity.velocity)
})

bot.on('kicked', reason => {
  console.log('\n[KICKED]')
  console.log(reason)
})

bot.on('error', err => {
  console.error('\n[ERROR]')
  console.error(err)
})

bot.on('end', () => {
  console.log('\n[END]')
})
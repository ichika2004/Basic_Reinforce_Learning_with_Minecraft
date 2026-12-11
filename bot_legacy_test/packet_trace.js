const mineflayer = require('mineflayer')

const bot = mineflayer.createBot({
  host: '172.20.48.1',
  port: 25565,
  username: 'PacketTraceBot',
  version: '1.16.5'
})

const interestingPackets = new Set([
  'position',
  'position_look',
  'entity_teleport',
  'rel_entity_move',
  'rel_entity_move_look',
  'entity_velocity',
  'update_health',
  'entity_status',
  'entity_metadata'
])

function findBadNumber (obj, path = 'data', seen = new Set()) {
  if (typeof obj === 'number') {
    if (!Number.isFinite(obj)) {
      return {
        path,
        value: obj
      }
    }
    return null
  }

  if (obj === null || typeof obj !== 'object') {
    return null
  }

  if (seen.has(obj)) {
    return null
  }

  seen.add(obj)

  if (Array.isArray(obj)) {
    for (let i = 0; i < obj.length; i++) {
      const result = findBadNumber(obj[i], `${path}[${i}]`, seen)

      if (result) {
        return result
      }
    }

    return null
  }

  for (const key of Object.keys(obj)) {
    const result = findBadNumber(
      obj[key],
      `${path}.${key}`,
      seen
    )

    if (result) {
      return result
    }
  }

  return null
}

bot._client.on('packet', (data, meta) => {
  if (!meta || !meta.name) {
    return
  }

  const packetName = meta.name
  const bad = findBadNumber(data)

  // 任何封包只要出現 NaN / Infinity，都印出來
  if (bad) {
    console.log('\n')
    console.log('========================================')
    console.log('!!! NON-FINITE VALUE IN SERVER PACKET !!!')
    console.log('========================================')
    console.log('packet =', packetName)
    console.log('bad =', bad)
    console.log('data =', data)
    console.log('bot position =', bot.entity?.position)
    console.log('bot velocity =', bot.entity?.velocity)
    console.trace()
    console.log('========================================')
  }

  if (!interestingPackets.has(packetName)) {
    return
  }

  // 還沒 spawn 時 entity 可能不存在
  const botId = bot.entity?.id

  // entity 類封包只追蹤自己的 entity
  if (
    [
      'entity_teleport',
      'rel_entity_move',
      'rel_entity_move_look',
      'entity_velocity',
      'entity_status',
      'entity_metadata'
    ].includes(packetName)
  ) {
    if (data.entityId !== botId) {
      return
    }
  }

  console.log('\n========== SERVER PACKET ==========')
  console.log('packet =', packetName)
  console.log('data =', data)
  console.log('botId =', botId)

  if (bot.entity) {
    console.log('bot position =', bot.entity.position)
    console.log('bot velocity =', bot.entity.velocity)
    console.log('health =', bot.health)
  }

  console.log('====================================')
})
bot.on('physicTick', () => {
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
    console.log('\n')
    console.log('========================================')
    console.log('!!! INVALID STATE AT PHYSIC TICK !!!')
    console.log('========================================')
    console.log('position =', p)
    console.log('velocity =', v)
    console.log('health =', bot.health)
    console.log('yaw =', bot.entity.yaw)
    console.log('pitch =', bot.entity.pitch)
    console.log('onGround =', bot.entity.onGround)
    console.trace()
    console.log('========================================')

    // 避免每個 physics tick 一直刷
    bot.removeAllListeners('physicTick')
  }
})
bot.once('spawn', () => {
  console.log('\n========================================')
  console.log('SPAWN')
  console.log('========================================')
  console.log('entity id =', bot.entity.id)
  console.log('position =', bot.entity.position)
  console.log('velocity =', bot.entity.velocity)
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
    console.log('\n')
    console.log('========================================')
    console.log('!!! BOT STATE BECAME INVALID !!!')
    console.log('========================================')
    console.log('position =', p)
    console.log('velocity =', v)
    console.log('health =', bot.health)
    console.log('yaw =', bot.entity.yaw)
    console.log('pitch =', bot.entity.pitch)
    console.trace()
    console.log('========================================')
  }
})

bot.on('health', () => {
  console.log('\n========== HEALTH EVENT ==========')
  console.log('health =', bot.health)
  console.log('position =', bot.entity.position)
  console.log('velocity =', bot.entity.velocity)
})

bot.on('kicked', reason => {
  console.log('\n========== KICKED ==========')
  console.log(reason)
})

bot.on('error', err => {
  console.log('\n========== ERROR ==========')
  console.error(err)
})

bot.on('end', () => {
  console.log('\n========== END ==========')
})
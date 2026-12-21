const player = document.getElementById('pair')
const chapters = document.getElementById('chapters')
const buttons = Array.from(chapters.querySelectorAll('button'))
const cases = [
  ['619002', document.getElementById('event').textContent, document.getElementById('why').textContent],
  ['619012', '走到谷底时要不要减速？', 'V100 在 187.98 秒跌倒。V103 在谷底维持较慢的步频，随后走完了整张地图。下图对齐了这两次仿真的倾角。'],
  ['619013', '最后一次摔倒之前', '旧版在 1094.24 秒跌倒。新版早在 413.16 秒就调整了 A3 坡顶的指令。两条路线很早就分开了，很难把结果归功于最后一个坡段。']
]
let active = -1
function show(index) {
  if (index === active) return
  active = index
  const [seed, title, body] = cases[index]
  document.getElementById('seed').textContent = 'MUJOCO　/　' + seed
  document.getElementById('event').textContent = title
  document.getElementById('why').textContent = body
  buttons.forEach((button, i) => button.setAttribute('aria-pressed', String(i === index)))
}
buttons.forEach((button, index) => button.addEventListener('click', () => {
  player.currentTime = index * 6
  show(index)
  player.play().catch(() => player.focus())
}))
player.addEventListener('timeupdate', () => show(Math.min(2, Math.floor(player.currentTime / 6))))
show(0)
chapters.hidden = false

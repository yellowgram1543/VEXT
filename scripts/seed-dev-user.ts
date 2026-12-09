import { PrismaClient } from '@prisma/client'

// Uses DATABASE_URL from .env (file:./dev.db -> prisma/dev.db)
const prisma = new PrismaClient()

async function main() {
  const user = await prisma.user.upsert({
    where: { id: 'guest-user' },
    update: {},
    create: {
      id: 'guest-user',
      name: 'Guest',
    },
  })
  console.log('Guest user ensured:', user.id)
}

main()
  .catch((e) => {
    console.error(e)
    process.exit(1)
  })
  .finally(async () => {
    await prisma.$disconnect()
  })

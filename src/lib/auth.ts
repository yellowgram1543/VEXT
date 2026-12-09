import { NextAuthOptions, getServerSession } from "next-auth";
import CredentialsProvider from "next-auth/providers/credentials";
import { PrismaAdapter } from "@next-auth/prisma-adapter";
import bcrypt from "bcrypt";
import { prisma } from "@/lib/prisma";

export const authOptions: NextAuthOptions = {
  adapter: PrismaAdapter(prisma),
  providers: [
    CredentialsProvider({
      name: "credentials",
      credentials: {
        email: { label: "Email", type: "text" },
        password: { label: "Password", type: "password" },
      },
      async authorize(credentials) {
        if (!credentials?.email || !credentials?.password) {
          throw new Error("Invalid credentials");
        }

        const user = await prisma.user.findUnique({
          where: { email: credentials.email },
        });

        if (!user || !user.password) {
          throw new Error("User not found");
        }

        const isPasswordCorrect = await bcrypt.compare(credentials.password, user.password);
        if (!isPasswordCorrect) {
          throw new Error("Invalid password");
        }

        return { id: user.id, name: user.name, email: user.email, image: user.image };
      },
    }),
  ],
  session: { strategy: "jwt" },
  callbacks: {
    // Put the database user id on the session so server code can read it.
    async jwt({ token, user }) {
      if (user) token.sub = user.id;
      return token;
    },
    async session({ session, token }) {
      if (session.user && token.sub) {
        (session.user as { id?: string }).id = token.sub;
      }
      return session;
    },
  },
  secret: process.env.NEXTAUTH_SECRET,
  pages: { signIn: "/login" },
};

/**
 * Until login/signup pages exist (Phase 2), everyone who is not signed in
 * shares this guest account. It is a real User row, so foreign keys hold.
 */
export const GUEST_USER_ID = "guest-user";

/**
 * Returns the id of the signed-in user, or the guest user's id.
 * Server-only: call from route handlers and server components.
 */
export async function getCurrentUserId(): Promise<string> {
  try {
    const session = await getServerSession(authOptions);
    const id = (session?.user as { id?: string } | undefined)?.id;
    if (id) return id;
  } catch (e) {
    console.warn("Could not read session, falling back to guest user:", e);
  }

  await prisma.user.upsert({
    where: { id: GUEST_USER_ID },
    create: { id: GUEST_USER_ID, name: "Guest" },
    update: {},
  });
  return GUEST_USER_ID;
}

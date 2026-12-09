import { createClient, type SanityClient } from 'next-sanity'

const projectId = process.env.NEXT_PUBLIC_SANITY_PROJECT_ID
const dataset = process.env.NEXT_PUBLIC_SANITY_DATASET || 'production'
const apiVersion = process.env.NEXT_PUBLIC_SANITY_API_VERSION || '2023-05-03'

/** Sanity is optional: without a project id the app runs on local JSON content only. */
export const isSanityConfigured = Boolean(projectId)

export const client: SanityClient | null = isSanityConfigured
  ? createClient({
      projectId,
      dataset,
      apiVersion,
      useCdn: process.env.NODE_ENV === 'production',
    })
  : null

/**
 * Helper to fetch data from Sanity with Next.js cache tags.
 * Returns null when Sanity is not configured.
 */
export async function fetchSanity<T>(query: string, params: Record<string, unknown> = {}): Promise<T> {
  if (!client) return null as T
  return client.fetch<T>(query, params, {
    next: {
      tags: ['content'],
    },
  })
}

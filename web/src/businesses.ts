// The sample businesses, as the API lists them.

export interface Business {
  business_id: string;
  name: string;
  industry: string;
  state: string;
  business_size: string;
}

export async function loadBusinesses(signal?: AbortSignal): Promise<Business[]> {
  const response = await fetch('/businesses', { signal });
  if (!response.ok) {
    // The API says what to do, such as which command builds the database.
    const problem = await response.json().catch(() => null) as { detail?: string } | null;
    throw new Error(problem?.detail ?? 'The API is not running. Start it from the project folder: '
      + 'uvicorn src.api.main:app');
  }
  return await response.json() as Business[];
}

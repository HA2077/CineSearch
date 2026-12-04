# Raw Data (Task 1.1)

The raw Kaggle TMDB CSV files are **not tracked by Git** (`data/raw/` is in `.gitignore`)
because they are too large for GitHub. Each team member downloads them locally.

## Files expected in `data/raw/`

| Local file | Kaggle dataset | Original file name | Size |
|---|---|---|---|
| `tmdb_movies.csv` | Full TMDB Movies Dataset 2024 (1M Movies) | `TMDB_movie_dataset_v11.csv` | ~677 MB |
| `tmdb_tv.csv` | Full TMDb TV Shows Dataset 2024 | `TMDB_tv_dataset_v3.csv` | ~79 MB |

## How to set up

1. Search Kaggle for the two dataset names above and download each as a zip.
2. Extract the CSV files into `data/raw/`.
3. Rename them to `tmdb_movies.csv` and `tmdb_tv.csv`.
4. Run `git status`: nothing under `data/raw/` should appear.

## Verified columns

**Movies:** `id`, `title`, `vote_average`, `vote_count`, `status`, `release_date`, `revenue`,
`runtime`, `adult`, `backdrop_path`, `budget`, `homepage`, `imdb_id`, `original_language`,
`original_title`, `overview`, `popularity`, `poster_path`, `tagline`, `genres`,
`production_companies`, `production_countries`, `spoken_languages`, `keywords`

**TV:** `id`, `name`, `number_of_seasons`, `number_of_episodes`, `original_language`,
`vote_count`, `vote_average`, `overview`, `adult`, `backdrop_path`, `first_air_date`,
`last_air_date`, `homepage`, `in_production`, `original_name`, `popularity`, `poster_path`,
`type`, `status`, `tagline`, `genres`, `created_by`, `languages`, `networks`,
`origin_country`, `spoken_languages`, `production_companies`, `production_countries`,
`episode_run_time`

## Notes

- **The TV dataset has no `keywords` column.** This needs a decision in Tasks 1.2/1.3
  (leave empty and rely on `genres`, `tagline`, `overview`, or find another source).
- Egyptian content before any filtering: 3255 movies with "Egypt" in `production_countries`
  and 828 series with "EG" in `origin_country`.
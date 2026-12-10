# Chapter experiment archives

Raw experiment records are grouped by chapter. Each archive preserves the original relative paths and includes per-step server bundles from the corresponding `validation/<section>` refs, where available.

The archives are not tracked on this branch. The local outer ZIP is `out/chapters-1-6-experiment-records-20261211.zip` (185,395,430 bytes; SHA-256 `0949D308189ABDC69E6B72F4282AB83BA222944C70E4813D0253C9702E017833`). Extract it first to get the chapter archives listed below.

| Chapter | Files | Uncompressed bytes | ZIP bytes | SHA-256 |
|---|---:|---:|---:|---|
| 1 | 9 | 383,093 | 355,253 | `E77E999A73E67F5D640A095FAAAF6D5316BD8F7E5D2D16C317BF529CCB159212` |
| 2 | 52 | 24,410,536 | 24,050,296 | `F47ED44D967E14DBBC9AD19E2621AEAB4BEFE041B5559AE6508AD71F87BF4E5C` |
| 3 | 15 | 1,099,997 | 1,043,894 | `8A1C91A36AC12BB9B40BFFB972282B489B1E4E1DFAFFDCF9626B62F144E271C5` |
| 4 | 37 | 399,061 | 384,056 | `E43E7FC0D08EE9A47E4EFEDBF97E98A2AF5F9C10489CBDF873F9F7BB9DE7A060` |
| 5, Part 1 (5.1–5.3) | 58 | 79,184,966 | 77,398,080 | `F775DCD596E152091A4875196838C4605B429AA426D5370771FA80094D5D8C34` |
| 5, Part 2 (5.4–5.5) | 42 | 17,640,616 | 17,545,208 | `2321EC7A7767ADC90EB8255E3DC923C7DC06A58CFEBC94A54720D689303C25E7` |
| 5, Part 3 (5.6–5.7) | 16 | 64,176,449 | 64,135,603 | `D13DBE718736CC87B41CFB070F9CC5A5D024B123F81DC6C42D7EAC7D4A0F77E4` |
| 6 | 41 | 883,297 | 480,423 | `97944DA20399EEEC066EBA67D4474CE1BF3E2AE556247D501613C59DF207F551` |

ZIP entries were extracted and checked against the staged source files by SHA-256 before source result files were removed from this branch. Chapter 1 records come from `validation/1.1`; section bundles for Chapters 2–6 come from their corresponding local `validation/<section>` refs. Chapter 5 is split into three ZIPs so each file remains below GitHub's 100 MB per-file limit; together they contain the full chapter record set.

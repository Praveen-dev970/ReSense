# MySQL Setup for ReSense (Windows)

This document describes the current development database configuration. It replaces older notes that incorrectly described MySQL as stopped, recommended SQLite as the active database, or used a different port.

## Current application configuration

The checked-in `textutils/settings.py` currently configures:

| Setting | Current value |
|---|---|
| Django database engine | MySQL |
| Database name | `autism` |
| Host | `127.0.0.1` |
| Port | `3307` |
| Username | `root` |
| Password | Locally configured in `textutils/settings.py` |

These are development settings, not production recommendations. Update them to match your local MySQL installation. Do not commit real passwords or production secrets.

## 1. Start and verify MySQL

Use Windows Services (`services.msc`) to locate and start the installed MySQL service. The service may be named `MySQL80` or something installation-specific.

PowerShell checks:

```powershell
Get-Service *mysql*
Test-NetConnection -ComputerName 127.0.0.1 -Port 3307
```

The port check must match the port configured in Django. If your MySQL server listens on 3306, update the Django database port or configure the server consistently.

## 2. Create the database

Connect with MySQL Workbench or the MySQL command-line client, then run:

```sql
CREATE DATABASE autism CHARACTER SET utf8mb4;
```

Use the database name configured in `textutils/settings.py`.

## 3. Configure Django connection details

Edit the `DATABASES['default']` section in `textutils/settings.py` to match your local MySQL host, port, database, user, and password. Keep credentials private. The current repository settings are local development configuration and should be reviewed before any deployment.

## 4. Apply Django migrations

From the activated project virtual environment:

```powershell
python manage.py migrate
python manage.py showmigrations
```

The project migrations include Django-managed questionnaire and video assessment models. The current application also contains legacy raw-SQL paths that refer to `users` and `vfiles`. Django migrations alone must not be assumed to create every legacy table.

Before using those legacy paths, inspect the SQL statements in `textutils/views.py` and ensure the corresponding tables and columns exist in your local database. Preserve existing data and back up the database before any schema changes.

## 5. Verify the Django connection

```powershell
python manage.py check
python manage.py migrate --check
```

The project also contains `test_mysql.py`, but inspect its connection parameters before running it; standalone diagnostic scripts may have their own database configuration.

## Troubleshooting

### Cannot connect to MySQL

- Confirm the Windows MySQL service is running.
- Confirm the port with `Test-NetConnection`.
- Confirm the host, port, database, username, and password in Django settings.
- Check that the `autism` database exists.

### Access denied

- Verify the MySQL account and password.
- Ensure the account has the required permissions on the `autism` database.
- Do not solve this by committing credentials to Git.

### Missing table errors

- Run `python manage.py showmigrations` and `python manage.py migrate`.
- Identify whether the missing table is Django-managed or a legacy raw-SQL table.
- Do not create guessed columns or alter existing tables without checking the SQL and current database schema first.

## Database safety

- Back up the database before schema changes.
- Do not commit database dumps containing user or participant information.
- Do not upload personal data or research participant records to public repositories.
- Use a dedicated, least-privilege database account for deployment.

For the complete application startup procedure, see [QUICKSTART.md](QUICKSTART.md).

_Last updated: 2 December 2026._

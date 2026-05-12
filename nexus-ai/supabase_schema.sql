-- 1. Conversations Table (Stores chat history)
CREATE TABLE conversations (
    id SERIAL PRIMARY KEY,
    session_id VARCHAR(100) NOT NULL,
    role VARCHAR(20) NOT NULL,
    content TEXT NOT NULL,
    model VARCHAR(100),
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX idx_conversations_session_id ON conversations(session_id);

-- 2. Uploaded Files Table (Tracks files stored in the system)
CREATE TABLE uploaded_files (
    id SERIAL PRIMARY KEY,
    file_id VARCHAR(64) UNIQUE NOT NULL,
    filename VARCHAR(255) NOT NULL,
    file_type VARCHAR(10) NOT NULL,
    path TEXT NOT NULL,
    size_bytes INTEGER DEFAULT 0,
    summary TEXT,
    insights JSONB,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX idx_uploaded_files_file_id ON uploaded_files(file_id);

-- 3. Tasks Table (Background scheduled tasks)
CREATE TABLE tasks (
    id SERIAL PRIMARY KEY,
    task_id VARCHAR(64) UNIQUE NOT NULL,
    name VARCHAR(200) NOT NULL,
    trigger_type VARCHAR(20) DEFAULT 'manual',
    cron_expr VARCHAR(100),
    steps_json JSONB,
    status VARCHAR(20) DEFAULT 'pending',
    last_run TIMESTAMP WITH TIME ZONE,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX idx_tasks_task_id ON tasks(task_id);

-- 4. Workflows Table (Multi-step automations)
CREATE TABLE workflows (
    id SERIAL PRIMARY KEY,
    workflow_id VARCHAR(64) UNIQUE NOT NULL,
    name VARCHAR(200) NOT NULL,
    steps_json JSONB,
    trigger VARCHAR(20) DEFAULT 'manual',
    cron_expr VARCHAR(100),
    status VARCHAR(20) DEFAULT 'pending',
    last_run TIMESTAMP WITH TIME ZONE,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX idx_workflows_workflow_id ON workflows(workflow_id);

-- 5. Reports Table (Generated PDFs/PPTXs)
CREATE TABLE reports (
    id SERIAL PRIMARY KEY,
    report_id VARCHAR(64) UNIQUE NOT NULL,
    report_type VARCHAR(20) NOT NULL,
    title VARCHAR(200) NOT NULL,
    file_path TEXT NOT NULL,
    file_id VARCHAR(64),
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX idx_reports_report_id ON reports(report_id);

-- 6. User Preferences
CREATE TABLE user_preferences (
    id SERIAL PRIMARY KEY,
    user_id VARCHAR(100) DEFAULT 'default' NOT NULL,
    key VARCHAR(100) NOT NULL,
    value TEXT,
    updated_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX idx_user_prefs_user_id ON user_preferences(user_id);

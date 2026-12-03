"use strict";

const API_BASE_URL = "http://127.0.0.1:8000";
const WORKFLOW_ENDPOINT = "/api/v1/workflow/run";
const WORKFLOW_URL = `${API_BASE_URL}${WORKFLOW_ENDPOINT}`;
const RESUME_CHARACTER_LIMIT = 10000;
const JOB_CHARACTER_LIMIT = 8000;

const form = document.querySelector("#analysis-form");
const resumeField = document.querySelector("#resume-text");
const jobDescriptionField = document.querySelector("#job-description");
const loadingState = document.querySelector("#loading-state");
const errorMessage = document.querySelector("#error-message");
const resultsSection = document.querySelector("#results-section");
const analyzeButton = form.querySelector('button[type="submit"]');
const analyzeButtonLabel = analyzeButton.querySelector("span");
const clearButton = document.querySelector("#clear-button");
const resumeCounter = document.querySelector("#resume-counter");
const jobCounter = document.querySelector("#job-counter");
const initialButtonLabel = analyzeButtonLabel.textContent;
let activeRequestController = null;
let isSubmitting = false;

function formatCharacterCount(count) {
  return new Intl.NumberFormat("en-US").format(count);
}

function updateCharacterCounter(field, counter, limit) {
  const count = field.value.length;
  counter.classList.toggle("is-at-limit", count === limit);
  counter.classList.toggle("is-over-limit", count > limit);
  field.classList.toggle("is-over-limit", count > limit);

  if (count === limit) {
    counter.textContent = `${formatCharacterCount(count)} / ${formatCharacterCount(limit)} characters - limit reached`;
  } else if (count > limit) {
    const excess = count - limit;
    counter.textContent = `${formatCharacterCount(count)} / ${formatCharacterCount(limit)} characters - ${formatCharacterCount(excess)} over limit`;
  } else {
    counter.textContent = `${formatCharacterCount(count)} / ${formatCharacterCount(limit)} characters`;
  }
}

function updateAllCharacterCounters() {
  updateCharacterCounter(resumeField, resumeCounter, RESUME_CHARACTER_LIMIT);
  updateCharacterCounter(jobDescriptionField, jobCounter, JOB_CHARACTER_LIMIT);
}

function restoreAnalyzeButton() {
  isSubmitting = false;
  analyzeButton.disabled = false;
  analyzeButtonLabel.textContent = initialButtonLabel;
  form.setAttribute("aria-busy", "false");
}

function resetInterface() {
  if (activeRequestController) {
    activeRequestController.abort();
    activeRequestController = null;
  }

  isSubmitting = false;
  resumeField.value = "";
  jobDescriptionField.value = "";
  resumeField.classList.remove("is-over-limit");
  jobDescriptionField.classList.remove("is-over-limit");
  hideError();
  hideLoading();
  hideResults();
  restoreAnalyzeButton();
  updateAllCharacterCounters();
  renderResults({});
  resumeField.focus();
}

function readResumeInput() {
  return resumeField.value.trim();
}

function readJobDescriptionInput() {
  return jobDescriptionField.value.trim();
}

function showLoading() {
  loadingState.hidden = false;
}

function hideLoading() {
  loadingState.hidden = true;
}

function showError(message) {
  errorMessage.textContent = message;
  errorMessage.hidden = false;
}

function hideError() {
  errorMessage.textContent = "";
  errorMessage.hidden = true;
}

function hideResults() {
  resultsSection.hidden = true;
}

function showResults() {
  resultsSection.hidden = false;
}

function isRecord(value) {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

function displayText(value) {
  if (typeof value === "string") {
    const text = value.trim();
    return text || null;
  }

  if (typeof value === "number" && Number.isFinite(value)) {
    return String(value);
  }

  return null;
}

function renderEmptyState(container, message = "No information provided by the workflow.") {
  container.replaceChildren();
  const emptyState = document.createElement("p");
  emptyState.className = "empty-state";
  emptyState.textContent = message;
  container.append(emptyState);
}

function renderList(
  container,
  values,
  { chips = false, ordered = false, emptyMessage } = {},
) {
  const items = Array.isArray(values)
    ? values.map(displayText).filter((value) => value !== null)
    : [];

  if (items.length === 0) {
    renderEmptyState(container, emptyMessage || "No items identified.");
    return;
  }

  container.replaceChildren();
  const list = document.createElement(chips ? "div" : ordered ? "ol" : "ul");
  list.className = chips
    ? "result-chip-list"
    : ordered
      ? "result-list result-list--ordered"
      : "result-list";

  for (const item of items) {
    const element = document.createElement(chips ? "span" : "li");
    if (chips) {
      element.className = "result-chip";
    }
    element.textContent = item;
    list.append(element);
  }

  container.append(list);
}

function renderQuestion(question) {
  if (typeof question === "string") {
    const text = displayText(question);
    return text ? { question: text } : null;
  }
  if (!isRecord(question)) {
    return null;
  }
  return {
    question: displayText(question.question),
    category: displayText(question.category),
    difficulty: displayText(question.difficulty),
    reason: displayText(question.reason),
  };
}

function renderQuestions(container, questions) {
  const items = Array.isArray(questions)
    ? questions.map(renderQuestion).filter((question) => question && question.question)
    : [];

  if (items.length === 0) {
    renderEmptyState(container, "No questions generated for this category.");
    return;
  }

  container.replaceChildren();
  const list = document.createElement("ol");
  list.className = "question-list";

  for (const item of items) {
    const listItem = document.createElement("li");
    const questionText = document.createElement("span");
    questionText.textContent = item.question;
    listItem.append(questionText);

    if (item.category || item.difficulty) {
      const metadata = document.createElement("div");
      metadata.className = "question-metadata";

      if (item.category) {
        const category = document.createElement("span");
        category.className = "question-category";
        category.textContent = item.category;
        metadata.append(category);
      }

      if (item.difficulty) {
        const difficulty = document.createElement("span");
        const difficultyClass = {
          Easy: "easy",
          Medium: "medium",
          Hard: "hard",
        }[item.difficulty] || "other";
        difficulty.className = `difficulty-badge difficulty-badge--${difficultyClass}`;
        difficulty.setAttribute("aria-label", `Difficulty: ${item.difficulty}`);
        difficulty.textContent = item.difficulty;
        metadata.append(difficulty);
      }

      listItem.append(metadata);
    }

    if (item.reason) {
      const reason = document.createElement("p");
      reason.className = "question-reason";
      reason.textContent = item.reason;
      listItem.append(reason);
    }

    list.append(listItem);
  }

  container.append(list);
}

function renderQuestionGroup(container, questions) {
  renderQuestions(container, questions);
}

function renderScore(
  value,
  scoreElement,
  emptyElement,
  { meter, meterFill, description } = {},
) {
  if (typeof value === "number" && Number.isFinite(value) && value >= 0 && value <= 100) {
    scoreElement.textContent = `${value} / 100`;
    scoreElement.hidden = false;
    emptyElement.hidden = true;
    if (meter && meterFill) {
      meter.setAttribute("aria-valuenow", String(value));
      meter.setAttribute("aria-valuetext", `${value} out of 100`);
      meterFill.style.width = `${value}%`;
    }
    return;
  }

  scoreElement.textContent = "--";
  scoreElement.hidden = true;
  emptyElement.hidden = false;
  if (meter && meterFill) {
    meter.setAttribute("aria-valuenow", "0");
    meter.setAttribute("aria-valuetext", description || "Score unavailable");
    meterFill.style.width = "0%";
  }
}

function renderScalar(element, value) {
  element.textContent = displayText(value) || "Not provided by the workflow.";
}

function renderProfileSummary(container, profile, fields, emptyMessage) {
  container.replaceChildren();
  const rows = [];

  if (isRecord(profile)) {
    for (const field of fields) {
      const value = profile[field.key];
      const values = Array.isArray(value)
        ? value.map(displayText).filter((item) => item !== null)
        : [];
      const scalar = Array.isArray(value) ? null : displayText(value);
      if (scalar || values.length > 0) {
        rows.push({ label: field.label, scalar, values });
      }
    }
  }

  if (rows.length === 0) {
    renderEmptyState(container, emptyMessage);
    return;
  }

  const details = document.createElement("dl");
  details.className = "profile-details";

  for (const row of rows) {
    const wrapper = document.createElement("div");
    const label = document.createElement("dt");
    label.textContent = row.label;
    const value = document.createElement("dd");
    if (row.scalar) {
      value.textContent = row.scalar;
    } else {
      const list = document.createElement("ul");
      list.className = "profile-value-list";
      for (const item of row.values) {
        const listItem = document.createElement("li");
        listItem.textContent = item;
        list.append(listItem);
      }
      value.append(list);
    }
    wrapper.append(label, value);
    details.append(wrapper);
  }

  container.append(details);
}

function renderCandidateSummary(container, profile) {
  renderProfileSummary(
    container,
    profile,
    [
      { key: "candidate_name", label: "Candidate" },
      { key: "education", label: "Education" },
      { key: "programming_languages", label: "Programming languages" },
      { key: "technical_skills", label: "Technical skills" },
    ],
    "Candidate details are not available.",
  );
}

function renderJobSummary(container, profile) {
  renderProfileSummary(
    container,
    profile,
    [
      { key: "company_name", label: "Company" },
      { key: "job_title", label: "Job title" },
      { key: "location", label: "Location" },
      { key: "experience_required", label: "Experience required" },
      { key: "required_skills", label: "Required skills" },
    ],
    "Job details are not available.",
  );
}

function renderCareerSummary(container, profile) {
  renderProfileSummary(
    container,
    profile,
    [
      { key: "job_title", label: "Job title" },
      { key: "required_skills", label: "Required skills" },
      { key: "preferred_skills", label: "Preferred skills" },
      { key: "responsibilities", label: "Responsibilities" },
      { key: "education_requirements", label: "Education requirements" },
    ],
    "Career analysis is not available.",
  );
}

function renderSkillPriorities(container, priorities) {
  const items = Array.isArray(priorities)
    ? priorities
        .filter(isRecord)
        .map((item) => ({
          skill: displayText(item.skill) || displayText(item.name),
          priority: displayText(item.priority),
          reason: displayText(item.reason),
        }))
        .filter((item) => item.skill || item.priority || item.reason)
    : [];

  container.replaceChildren();
  if (items.length === 0) {
    renderEmptyState(container, "No items identified.");
    return;
  }

  const list = document.createElement("ul");
  list.className = "priority-list";
  for (const item of items) {
    const row = document.createElement("li");
    const details = document.createElement("div");
    details.className = "priority-details";
    if (item.skill) {
      const skill = document.createElement("span");
      skill.className = "priority-skill";
      skill.textContent = item.skill;
      details.append(skill);
    }
    if (item.reason) {
      const reason = document.createElement("p");
      reason.className = "priority-reason";
      reason.textContent = item.reason;
      details.append(reason);
    }
    row.append(details);
    if (item.priority) {
      const priority = document.createElement("span");
      priority.className = "priority-label";
      priority.setAttribute("aria-label", `Priority: ${item.priority}`);
      priority.textContent = item.priority;
      row.append(priority);
    }
    list.append(row);
  }
  container.append(list);
}

function renderLearningRecommendations(container, recommendations) {
  renderList(container, recommendations, {
    ordered: true,
    emptyMessage: "No learning recommendations available.",
  });
}

function renderRecommendedFocusAreas(container, focusAreas) {
  renderList(container, focusAreas, {
    ordered: true,
    emptyMessage: "No focus areas recommended.",
  });
}

function uniqueTextItems(...groups) {
  const seen = new Set();
  const items = [];

  for (const group of groups) {
    if (!Array.isArray(group)) {
      continue;
    }
    for (const value of group) {
      const text = displayText(value);
      if (text && !seen.has(text)) {
        seen.add(text);
        items.push(text);
      }
    }
  }

  return items;
}

function renderResults(result) {
  const workflow = isRecord(result) ? result : {};
  const jobMatch = isRecord(workflow.job_match) ? workflow.job_match : {};
  const skillGap = isRecord(workflow.skill_gap) ? workflow.skill_gap : {};
  const interview = isRecord(workflow.interview_preparation)
    ? workflow.interview_preparation
    : {};

  renderScore(
    jobMatch.overall_match_score,
    document.querySelector("#overall-match-score"),
    document.querySelector("#overall-match-score-empty"),
    {
      meter: document.querySelector("#overall-match-meter"),
      meterFill: document.querySelector("#overall-match-meter-fill"),
    },
  );
  renderCandidateSummary(
    document.querySelector("#candidate-summary"),
    workflow.candidate_profile,
  );
  renderJobSummary(document.querySelector("#job-summary"), workflow.job_profile);
  renderCareerSummary(
    document.querySelector("#career-summary"),
    workflow.career_analysis,
  );
  renderList(
    document.querySelector("#matching-skills"),
    jobMatch.matching_skills,
    { chips: true },
  );
  renderList(document.querySelector("#missing-skills"), jobMatch.missing_skills);
  renderList(
    document.querySelector("#matching-technologies"),
    jobMatch.matching_technologies,
  );
  renderList(
    document.querySelector("#missing-technologies"),
    jobMatch.missing_technologies,
  );
  renderList(
    document.querySelector("#matching-keywords"),
    jobMatch.matching_keywords,
  );
  renderScore(
    skillGap.overall_skill_gap_score,
    document.querySelector("#skill-gap-score"),
    document.querySelector("#skill-gap-score-empty"),
    {
      meter: document.querySelector("#skill-gap-meter"),
      meterFill: document.querySelector("#skill-gap-meter-fill"),
    },
  );
  renderList(
    document.querySelector("#missing-required-skills"),
    skillGap.missing_required_skills,
  );
  renderList(
    document.querySelector("#missing-preferred-skills"),
    skillGap.missing_preferred_skills,
  );
  renderList(
    document.querySelector("#skill-gap-missing-technologies"),
    skillGap.missing_technologies,
  );
  renderSkillPriorities(
    document.querySelector("#skill-priorities"),
    skillGap.skill_priorities,
  );
  renderList(
    document.querySelector("#career-strengths"),
    uniqueTextItems(jobMatch.strengths, skillGap.strengths),
  );
  renderList(
    document.querySelector("#career-weaknesses"),
    jobMatch.weaknesses,
  );
  renderLearningRecommendations(
    document.querySelector("#learning-recommendations"),
    skillGap.learning_recommendations,
  );

  renderQuestionGroup(
    document.querySelector("#technical-questions"),
    interview.technical_questions,
  );
  renderQuestionGroup(
    document.querySelector("#hr-questions"),
    interview.hr_questions,
  );
  renderQuestionGroup(
    document.querySelector("#project-questions"),
    interview.project_questions,
  );
  renderQuestionGroup(
    document.querySelector("#skill-gap-questions"),
    interview.skill_gap_questions,
  );
  renderList(
    document.querySelector("#preparation-topics"),
    interview.preparation_topics,
  );
  renderRecommendedFocusAreas(
    document.querySelector("#recommended-focus-areas"),
    interview.recommended_focus_areas,
  );

  renderScalar(
    document.querySelector("#routing-decision"),
    workflow.routing_decision,
  );
  renderScalar(
    document.querySelector("#workflow-status"),
    workflow.workflow_status,
  );
  renderScalar(
    document.querySelector("#workflow-reason"),
    workflow.workflow_reason,
  );
  renderList(
    document.querySelector("#workflow-errors"),
    workflow.errors,
    { emptyMessage: "No workflow messages provided." },
  );
}

async function handleAnalyze(event) {
  event.preventDefault();
  if (isSubmitting) {
    return;
  }

  hideError();
  hideLoading();
  hideResults();

  const resumeText = readResumeInput();
  const jobDescription = readJobDescriptionInput();

  if (!resumeText) {
    showError("Enter your resume before starting the analysis.");
    resumeField.focus();
    return;
  }

  if (!jobDescription) {
    showError("Enter a job description before starting the analysis.");
    jobDescriptionField.focus();
    return;
  }

  if (resumeField.value.length > RESUME_CHARACTER_LIMIT) {
    showError(
      `The resume is over the ${formatCharacterCount(RESUME_CHARACTER_LIMIT)}-character limit. Remove ${formatCharacterCount(resumeField.value.length - RESUME_CHARACTER_LIMIT)} characters.`,
    );
    resumeField.focus();
    return;
  }

  if (jobDescriptionField.value.length > JOB_CHARACTER_LIMIT) {
    showError(
      `The job description is over the ${formatCharacterCount(JOB_CHARACTER_LIMIT)}-character limit. Remove ${formatCharacterCount(jobDescriptionField.value.length - JOB_CHARACTER_LIMIT)} characters.`,
    );
    jobDescriptionField.focus();
    return;
  }

  isSubmitting = true;
  analyzeButton.disabled = true;
  analyzeButtonLabel.textContent = "Analyzing...";
  form.setAttribute("aria-busy", "true");
  showLoading();
  const requestController = new AbortController();
  activeRequestController = requestController;

  try {
    const response = await fetch(WORKFLOW_URL, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({ resume_text: resumeText, job_description: jobDescription }),
      signal: requestController.signal,
    });

    if (activeRequestController !== requestController) {
      return;
    }

    if (!response.ok) {
      if (response.status === 422) {
        showError("Please check your resume and job description, then try again.");
      } else if (response.status === 500) {
        showError("Something went wrong while analyzing your profile. Please try again.");
      } else {
        showError("The analysis request could not be completed. Please try again.");
      }
      return;
    }

    let result;
    try {
      result = await response.json();
    } catch {
      showError("The backend returned an unreadable response. Please try again.");
      return;
    }

    if (activeRequestController !== requestController) {
      return;
    }

    renderResults(result);
    showResults();
  } catch (error) {
    if (error instanceof DOMException && error.name === "AbortError") {
      return;
    }
    showError(
      "Unable to connect to the backend. Make sure the FastAPI server is running and try again.",
    );
  } finally {
    if (activeRequestController === requestController) {
      activeRequestController = null;
      hideLoading();
      restoreAnalyzeButton();
    }
  }
}

form.addEventListener("submit", handleAnalyze);
clearButton.addEventListener("click", resetInterface);

resumeField.addEventListener("input", () => {
  updateCharacterCounter(resumeField, resumeCounter, RESUME_CHARACTER_LIMIT);
  hideError();
});

jobDescriptionField.addEventListener("input", () => {
  updateCharacterCounter(jobDescriptionField, jobCounter, JOB_CHARACTER_LIMIT);
  hideError();
});

updateAllCharacterCounters();

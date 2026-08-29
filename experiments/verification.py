import re
from urllib.parse import urlparse

import spacy
from ddgs import DDGS


# ============================================================
# LOAD NLP MODEL
# ============================================================

nlp = spacy.load("en_core_web_sm")


# ============================================================
# EXTRACT URLS
# ============================================================

def extract_urls(text):
    pattern = r"(https?://[^\s]+|www\.[^\s]+)"

    urls = re.findall(
        pattern,
        text,
        re.IGNORECASE
    )

    cleaned_urls = []

    for url in urls:

        url = url.rstrip(
            ".,!?;:)]}"
        )

        if url not in cleaned_urls:
            cleaned_urls.append(url)

    return cleaned_urls


# ============================================================
# EXTRACT EMAILS
# ============================================================

def extract_emails(text):
    pattern = (
        r"\b[A-Za-z0-9._%+-]+"
        r"@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
    )

    emails = re.findall(
        pattern,
        text
    )

    return list(dict.fromkeys(emails))


# ============================================================
# EXTRACT PHONE NUMBERS
# ============================================================

def extract_phone_numbers(text):
    pattern = (
        r"(?<!\d)"
        r"(?:\+91[\s-]?)?"
        r"[6-9]\d{4}[\s-]?\d{5}"
        r"(?!\d)"
    )

    phones = re.findall(
        pattern,
        text
    )

    return list(dict.fromkeys(phones))


# ============================================================
# EXTRACT ORGANIZATIONS
# ============================================================

def extract_organization_candidates(text):

    document = nlp(text)

    organizations = []

    for entity in document.ents:

        if entity.label_ == "ORG":

            organization = entity.text.strip(
                " .,!?;:-"
            )

            if not organization:
                continue

            if organization.lower() not in [
                item.lower()
                for item in organizations
            ]:

                organizations.append(
                    organization
                )

    return organizations


# ============================================================
# EXTRACT CONTACT INFORMATION
# ============================================================

def extract_contacts(text):

    return {
        "urls": extract_urls(text),
        "emails": extract_emails(text),
        "phones": extract_phone_numbers(text)
    }


# ============================================================
# GET DOMAIN
# ============================================================

def get_domain(url):

    if not url.startswith(
        ("http://", "https://")
    ):

        url = "https://" + url

    parsed = urlparse(url)

    domain = parsed.netloc.lower()

    if domain.startswith("www."):
        domain = domain[4:]

    return domain


# ============================================================
# WEB SEARCH
# ============================================================

def search_web(query, max_results=5):

    results = []

    try:

        with DDGS() as ddgs:

            search_results = ddgs.text(
                query,
                max_results=max_results
            )

            for result in search_results:

                results.append({
                    "title": result.get(
                        "title",
                        ""
                    ),
                    "url": result.get(
                        "href",
                        ""
                    ),
                    "description": result.get(
                        "body",
                        ""
                    )
                })

    except Exception as error:

        return {
            "success": False,
            "error": str(error),
            "results": []
        }

    return {
        "success": True,
        "error": None,
        "results": results
    }


# ============================================================
# THIRD-PARTY DOMAINS
# ============================================================

THIRD_PARTY_DOMAINS = {
    "wikipedia.org",
    "linkedin.com",
    "facebook.com",
    "instagram.com",
    "youtube.com",
    "x.com",
    "twitter.com",
    "reddit.com",
    "quora.com",
    "indeed.com",
    "glassdoor.com",
    "crunchbase.com",
    "zoominfo.com",
    "rocketreach.co",
    "hr-contacts.com",
    "yelp.com",
    "trustpilot.com"
}


# ============================================================
# THIRD-PARTY CHECK
# ============================================================

def is_third_party_domain(domain):

    domain = domain.lower()

    for blocked in THIRD_PARTY_DOMAINS:

        if (
            domain == blocked
            or domain.endswith(
                "." + blocked
            )
        ):

            return True

    return False


# ============================================================
# ORGANIZATION WORDS
# ============================================================

def organization_words(name):

    words = re.findall(
        r"[a-z0-9]+",
        name.lower()
    )

    stop_words = {
        "the",
        "and",
        "of",
        "for",
        "at",
        "inc",
        "ltd",
        "limited",
        "llc",
        "company",
        "corporation",
        "corp",
        "private",
        "pvt"
    }

    return [
        word
        for word in words
        if (
            len(word) >= 3
            and word not in stop_words
        )
    ]


# ============================================================
# LIKELY OFFICIAL DOMAIN
# ============================================================

def looks_like_official_domain(
    organization,
    url
):

    domain = get_domain(url)

    if not domain:
        return False

    if is_third_party_domain(domain):
        return False

    words = organization_words(
        organization
    )

    if not words:
        return False

    domain_name = domain.split(
        "."
    )[0]

    for word in words:

        if (
            domain_name == word
            or word in domain_name
        ):

            return True

    matches = sum(
        1
        for word in words
        if word in domain
    )

    return matches >= max(
        1,
        len(words) // 2
    )


# ============================================================
# SEARCH ORGANIZATION
# ============================================================

def search_organization(name):

    query = f'"{name}" official website'

    search = search_web(
        query,
        max_results=8
    )

    official_candidates = []

    if search["success"]:

        seen_domains = set()

        for result in search["results"]:

            result_url = result.get(
                "url",
                ""
            )

            if not result_url:
                continue

            domain = get_domain(
                result_url
            )

            if not domain:
                continue

            if domain in seen_domains:
                continue

            if is_third_party_domain(
                domain
            ):
                continue

            if looks_like_official_domain(
                name,
                result_url
            ):

                seen_domains.add(
                    domain
                )

                official_candidates.append(
                    result
                )

    return {
        "organization": name,
        "search": search,
        "official_candidates":
            official_candidates
    }


# ============================================================
# EMAIL DOMAIN
# ============================================================

def get_email_domain(email):

    if "@" not in email:
        return ""

    return email.split(
        "@",
        1
    )[1].lower()


# ============================================================
# DOMAIN MATCHING
# ============================================================

def domain_matches(
    message_domain,
    official_domains
):

    message_domain = message_domain.lower()

    for official_domain in official_domains:

        official_domain = official_domain.lower()

        if (
            message_domain == official_domain
            or message_domain.endswith(
                "." + official_domain
            )
        ):

            return True

    return False


def url_matches_official_domain(
    url,
    official_domains
):

    return domain_matches(
        get_domain(url),
        official_domains
    )


def email_matches_official_domain(
    email,
    official_domains
):

    return domain_matches(
        get_email_domain(email),
        official_domains
    )


# ============================================================
# CLAIM TYPE DETECTION
# ============================================================

def detect_claim_types(text):

    text_lower = text.lower()

    claims = []

    internship_terms = [
        "internship",
        "intern",
        "job offer",
        "job opportunity",
        "employment",
        "recruitment",
        "placement drive",
        "campus placement",
        "career opportunity"
    ]

    scholarship_terms = [
        "scholarship",
        "student grant",
        "education grant",
        "tuition grant",
        "scholarship amount",
        "scholarship application"
    ]

    education_terms = [
        "admission notice",
        "exam notice",
        "exam schedule",
        "college admission",
        "university admission",
        "university notice",
        "college notice",
        "semester examination"
    ]

    financial_terms = [
        "payment",
        "processing fee",
        "registration fee",
        "application fee",
        "refund",
        "cash",
        "reward",
        "money transfer"
    ]

    security_terms = [
        "otp",
        "password",
        "pin",
        "cvv",
        "verification code",
        "verify your account",
        "account blocked",
        "account suspended"
    ]

    if any(
        term in text_lower
        for term in internship_terms
    ):

        claims.append(
            "internship/job"
        )

    if any(
        term in text_lower
        for term in scholarship_terms
    ):

        claims.append(
            "scholarship"
        )

    if any(
        term in text_lower
        for term in education_terms
    ):

        claims.append(
            "education/college"
        )

    if any(
        term in text_lower
        for term in financial_terms
    ):

        claims.append(
            "financial"
        )

    if any(
        term in text_lower
        for term in security_terms
    ):

        claims.append(
            "account/security"
        )

    return claims


# ============================================================
# CLAIM SEARCH QUERIES
# ============================================================

def build_claim_queries(
    organization,
    claims,
    text
):

    queries = []

    for claim in claims:

        if claim == "internship/job":

            queries.append(
                f'"{organization}" internship official'
            )

            queries.append(
                f'"{organization}" careers internship'
            )

        elif claim == "scholarship":

            queries.append(
                f'"{organization}" scholarship official'
            )

            queries.append(
                f'"{organization}" scholarship announcement'
            )

        elif claim == "education/college":

            queries.append(
                f'"{organization}" official announcement'
            )

        elif claim == "financial":

            queries.append(
                f'"{organization}" payment official'
            )

        elif claim == "account/security":

            queries.append(
                f'"{organization}" account security official'
            )


    # Add a focused message query
    ignored_words = {
        "congratulations",
        "selected",
        "selection",
        "please",
        "click",
        "immediately",
        "contact",
        "apply",
        "official",
        "message",
        "verify",
        "your",
        "you",
        "have",
        "been",
        "for",
        "the",
        "and",
        "with",
        "this",
        "that",
        "from",
        "at"
    }

    important_words = []

    for word in re.findall(
        r"[a-zA-Z0-9]+",
        text.lower()
    ):

        if (
            len(word) >= 5
            and word not in ignored_words
            and word not in important_words
        ):

            important_words.append(
                word
            )

    if important_words:

        query_words = " ".join(
            important_words[:6]
        )

        queries.append(
            f'"{organization}" {query_words}'
        )

    return list(
        dict.fromkeys(queries)
    )


# ============================================================
# SEARCH CLAIM EVIDENCE
# ============================================================

def search_claim_evidence(
    organization,
    claims,
    text
):

    queries = build_claim_queries(
        organization,
        claims,
        text
    )

    evidence = []

    for query in queries:

        result = search_web(
            query,
            max_results=5
        )

        evidence.append({
            "query": query,
            "success": result["success"],
            "error": result["error"],
            "results": result["results"]
        })

    return evidence


# ============================================================
# COMPLETE VERIFICATION
# ============================================================

def verify_message(text):

    contacts = extract_contacts(
        text
    )

    organizations = (
        extract_organization_candidates(
            text
        )
    )

    claims = detect_claim_types(
        text
    )

    organization_results = []

    official_domains = []

    # --------------------------------------------------------
    # Organization search
    # --------------------------------------------------------

    for organization in organizations:

        result = search_organization(
            organization
        )

        candidates = result[
            "official_candidates"
        ]

        domains = []

        for candidate in candidates:

            domain = get_domain(
                candidate["url"]
            )

            if not domain:
                continue

            if domain not in domains:

                domains.append(
                    domain
                )

            if domain not in official_domains:

                official_domains.append(
                    domain
                )

        organization_results.append({
            "organization":
                organization,

            "search_success":
                result["search"]["success"],

            "search_error":
                result["search"]["error"],

            "official_candidates":
                candidates,

            "official_domains":
                domains
        })


    # --------------------------------------------------------
    # Claim evidence
    # --------------------------------------------------------

    claim_evidence = []

    for organization in organizations:

        evidence = search_claim_evidence(
            organization,
            claims,
            text
        )

        claim_evidence.append({
            "organization":
                organization,

            "evidence":
                evidence
        })


    # --------------------------------------------------------
    # URL comparison
    # --------------------------------------------------------

    url_results = []

    for url in contacts["urls"]:

        url_results.append({
            "url": url,
            "domain": get_domain(url),
            "matches_official_domain":
                url_matches_official_domain(
                    url,
                    official_domains
                )
        })


    # --------------------------------------------------------
    # Email comparison
    # --------------------------------------------------------

    email_results = []

    for email in contacts["emails"]:

        email_results.append({
            "email": email,
            "domain":
                get_email_domain(email),
            "matches_official_domain":
                email_matches_official_domain(
                    email,
                    official_domains
                )
        })


    # ========================================================
    # EVIDENCE FLAGS
    # ========================================================

    has_organization = bool(
        organizations
    )

    has_official_domain = bool(
        official_domains
    )

    has_url = bool(
        url_results
    )

    has_email = bool(
        email_results
    )

    url_match = any(
        item[
            "matches_official_domain"
        ]
        for item in url_results
    )

    email_match = any(
        item[
            "matches_official_domain"
        ]
        for item in email_results
    )

    url_mismatch = (
        has_url
        and has_official_domain
        and not url_match
    )

    email_mismatch = (
        has_email
        and has_official_domain
        and not email_match
    )


    # ========================================================
    # VERIFICATION STATUS
    # ========================================================

    if (
        has_organization
        and has_official_domain
        and (
            url_mismatch
            or email_mismatch
        )
    ):

        status = (
            "CONTRADICTED / HIGH CONCERN"
        )

        status_description = (
            "The organization appears to exist, but "
            "one or more contact details in the message "
            "do not match its likely official domain."
        )


    elif (
        has_organization
        and has_official_domain
        and (
            url_match
            or email_match
        )
    ):

        status = (
            "SUPPORTED BY OFFICIAL DOMAIN"
        )

        status_description = (
            "The organization was identified and at least "
            "one website or email domain in the message "
            "matches a likely official organization domain. "
            "This does not by itself verify the specific claim."
        )


    elif (
        has_organization
        and has_official_domain
    ):

        status = (
            "COULD NOT VERIFY"
        )

        status_description = (
            "The organization appears to exist, but the "
            "available evidence does not confirm the "
            "specific claim in this message."
        )


    else:

        status = (
            "COULD NOT VERIFY"
        )

        status_description = (
            "There is not enough reliable evidence to "
            "independently verify this message."
        )


    return {
        "contacts":
            contacts,

        "organizations":
            organizations,

        "claims":
            claims,

        "organizations_details":
            organization_results,

        "official_domains":
            official_domains,

        "url_results":
            url_results,

        "email_results":
            email_results,

        "claim_evidence":
            claim_evidence,

        "status":
            status,

        "status_description":
            status_description
    }


# ============================================================
# DIRECT TEST
# ============================================================

if __name__ == "__main__":

    print("=" * 60)
    print("STUDENTSHIELD VERIFICATION ENGINE")
    print("=" * 60)

    while True:

        message = input(
            "\nMessage: "
        )

        if message.lower().strip() == "exit":
            break

        print(
            "\nCollecting verification evidence..."
        )

        result = verify_message(
            message
        )


        print(
            "\nOrganizations:"
        )

        if result["organizations"]:

            for organization in result[
                "organizations"
            ]:

                print(
                    "•",
                    organization
                )

        else:

            print(
                "• None"
            )


        print(
            "\nClaims:"
        )

        if result["claims"]:

            for claim in result["claims"]:

                print(
                    "•",
                    claim
                )

        else:

            print(
                "• None"
            )


        print(
            "\nLikely official domains:"
        )

        if result["official_domains"]:

            for domain in result[
                "official_domains"
            ]:

                print(
                    "•",
                    domain
                )

        else:

            print(
                "• None identified"
            )


        print(
            "\nURL comparison:"
        )

        if result["url_results"]:

            for item in result[
                "url_results"
            ]:

                if item[
                    "matches_official_domain"
                ]:

                    print(
                        "✅",
                        item["url"],
                        "matches"
                    )

                else:

                    print(
                        "⚠️",
                        item["url"],
                        "does not match"
                    )

        else:

            print(
                "• No URL"
            )


        print(
            "\nEmail comparison:"
        )

        if result["email_results"]:

            for item in result[
                "email_results"
            ]:

                if item[
                    "matches_official_domain"
                ]:

                    print(
                        "✅",
                        item["email"],
                        "matches"
                    )

                else:

                    print(
                        "⚠️",
                        item["email"],
                        "does not match"
                    )

        else:

            print(
                "• No email"
            )


        print(
            "\nClaim evidence:"
        )

        if result["claim_evidence"]:

            for group in result[
                "claim_evidence"
            ]:

                print(
                    "\nOrganization:",
                    group["organization"]
                )

                for evidence in group[
                    "evidence"
                ]:

                    print(
                        "\nQuery:",
                        evidence["query"]
                    )

                    if not evidence["success"]:

                        print(
                            "Search failed:",
                            evidence["error"]
                        )

                        continue

                    if evidence["results"]:

                        for item in evidence[
                            "results"
                        ]:

                            print(
                                "•",
                                item["title"]
                            )

                            print(
                                " ",
                                item["url"]
                            )

                    else:

                        print(
                            "• No results found"
                        )

        else:

            print(
                "• No claim evidence available"
            )


        print(
            "\nVerification Status:"
        )

        print(
            result["status"]
        )

        print(
            result["status_description"]
        )
/** Privacy Policy and Terms of Service. Plain-language; describes what the site actually does. */
import type { ReactNode } from "react";
import { Link } from "react-router-dom";
import { Card, PageHeader } from "../components/Common";

export const LEGAL_UPDATED = "November 14, 2026";
const TERMS_UPDATED = "December 24, 2026";
// built at runtime so plain-HTML email scrapers do not find it in the page source
const EMAIL = ["jackanderson0616", "gmail.com"].join("@");
const Mail = () => <a href={`mailto:${EMAIL}`}>{EMAIL}</a>;

function Section({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="legal-section">
      <h2>{title}</h2>
      {children}
    </section>
  );
}

export function PrivacyPolicy() {
  return (
    <>
      <PageHeader title="Privacy Policy">Last updated {LEGAL_UPDATED}</PageHeader>
      <Card>
        <div className="legal">
          <p>
            This policy explains what information MMA Predictor ("the site", "we", "us"), available at mmapredictor.net, collects when you
            visit, and how it is used. The short version: the site has no accounts, sets no cookies, shows no ads and does not sell or share
            your personal information.
          </p>

          <Section title="1. Information we collect">
            <ul>
              <li>
                <strong>Visitor statistics.</strong> We use Cloudflare Web Analytics to count visits. It does not use cookies or track you across
                other websites. It records aggregate information such as the pages viewed, the referring website, the approximate country (derived
                from your IP address), and your browser, operating system and device type. We see only totals, not individual visitors.
              </li>
              <li>
                <strong>Server logs.</strong> The site is hosted by Netlify. Like any web host, Netlify processes technical data needed to deliver
                pages and protect the service, such as your IP address, browser user agent, the requested address and the time of the request.
              </li>
              <li>
                <strong>Your theme choice.</strong> If you switch between the light and dark theme, that choice is saved in your own browser's
                local storage so it is remembered next time. It never leaves your device and you can clear it in your browser settings.
              </li>
              <li>
                <strong>Emails you send us.</strong> If you contact us by email, we receive your email address and whatever you write, and use
                them only to reply.
              </li>
            </ul>
            <p>
              We do not collect names, accounts, passwords, payment details or precise location, and the site has no sign-up, comments or forms.
              Searches, filters, charts and fight simulations you make on the site run in your browser and are not sent to us.
            </p>
          </Section>

          <Section title="2. How we use information">
            <p>
              Only to run, secure and improve the site - for example to see which pages are popular and to fix problems. We do not use it for
              advertising or profiling, and we do not sell, rent or trade personal information.
            </p>
          </Section>

          <Section title="3. Service providers">
            <p>Information is processed on our behalf by:</p>
            <ul>
              <li><strong>Netlify</strong> (website hosting) - see Netlify's privacy policy.</li>
              <li><strong>Cloudflare</strong> (cookie-free web analytics) - see Cloudflare's privacy policy.</li>
              <li><strong>GitHub</strong> (stores the code and runs the daily data update; it does not receive visitor data).</li>
            </ul>
            <p>These providers may process data in the United States and other countries where they operate.</p>
          </Section>

          <Section title="4. Cookies">
            <p>
              The site itself does not set cookies, and the analytics we use is cookie-free, so there is no cookie banner. Your hosting provider or
              browser may still use technically necessary mechanisms to deliver the site securely.
            </p>
          </Section>

          <Section title="5. Data retention">
            <p>
              Aggregate statistics are kept by Cloudflare for its standard reporting period. Netlify keeps server logs for a limited time under its
              own policy. Emails are kept only as long as needed to handle your message.
            </p>
          </Section>

          <Section title="6. Your rights">
            <p>
              Depending on where you live (for example under the GDPR in the EU/UK or state privacy laws such as the CCPA in California), you may
              have the right to ask what personal information we hold about you, to have it corrected or deleted, or to object to its use. Because
              we hold almost no personal information, most requests can be answered quickly - email <Mail />. We do not sell or "share" personal
              information as those terms are defined in California law.
            </p>
          </Section>

          <Section title="7. Children">
            <p>
              The site is not directed at children under 13 and we do not knowingly collect personal information from them. If you believe a child
              has sent us personal information, contact us and we will delete it.
            </p>
          </Section>

          <Section title="8. Links to other websites">
            <p>The site links to other websites (for example data sources). Their privacy practices are their own.</p>
          </Section>

          <Section title="9. Changes and contact">
            <p>
              We may update this policy; the date above shows the latest version. Questions: <Mail />. See also the{" "}
              <Link to="/terms">Terms of Service</Link>.
            </p>
          </Section>
        </div>
      </Card>
    </>
  );
}

export function TermsOfService() {
  return (
    <>
      <PageHeader title="Terms of Service">Last updated {TERMS_UPDATED}</PageHeader>
      <Card>
        <div className="legal">
          <p>
            These terms apply to your use of MMA Predictor at mmapredictor.net ("the site", "we", "us"). By using the site you agree to them. If
            you do not agree, please do not use the site.
          </p>

          <Section title="1. What the site is">
            <p>
              MMA Predictor is an independent hobby project that publishes statistical estimates about mixed martial arts: which bouts are likely to
              headline upcoming events, picks for individual fights, long-range title chances, hypothetical fight simulations and historical
              statistics. All of it is <strong>for information and entertainment only</strong>.
            </p>
          </Section>

          <Section title="2. No affiliation">
            <p>
              The site is <strong>not affiliated with, endorsed by, sponsored by or connected to</strong> the Ultimate Fighting Championship (UFC),
              Zuffa, LLC, TKO Group Holdings, any other promotion, or any fighter. "UFC" and other names, event titles and marks are trademarks of
              their respective owners and are used only to identify the events and athletes the statistics refer to. Fighter names and public
              sporting records are used for factual, statistical commentary.
            </p>
          </Section>

          <Section title="3. Predictions are not guarantees - and not betting advice">
            <p>
              Every prediction, probability, pick, simulation and forecast on the site is an estimate produced by a statistical model from public
              data. Models are often wrong; MMA results are highly unpredictable; accuracy figures describe past tests, not future results; and
              hypothetical match-ups (for example fighters from different years) are entertainment, not forecasts.
            </p>
            <p>
              <strong>Nothing on the site is betting, gambling, financial or professional advice.</strong> Do not rely on it to place wagers or
              make any decision with financial consequences. If you choose to gamble, you do so entirely at your own risk, only where it is legal
              for you, and only if you are of legal age. If gambling is causing you problems, help is available - in the US call or text
              1-800-GAMBLER.
            </p>
          </Section>

          <Section title="4. Accuracy of data">
            <p>
              The site is built automatically from public sources (such as UFCStats, ESPN, Wikipedia and the World Bank) that can contain errors,
              omissions or delays, and our processing can introduce mistakes. We provide the data and statistics "as is" without any guarantee that
              they are accurate, complete or current. If you spot an error, please tell us at <Mail /> and we will look into it.
            </p>
          </Section>

          <Section title="5. Acceptable use">
            <p>You agree not to:</p>
            <ul>
              <li>use the site in any way that is unlawful or that infringes anyone's rights;</li>
              <li>attempt to disrupt, overload or gain unauthorised access to the site or its hosting;</li>
              <li>systematically copy or download the site's content or data in bulk, or use automated tools to do so, without permission;</li>
              <li>present the site's content as your own, or republish it commercially, without permission.</li>
            </ul>
            <p>Sharing links, screenshots or short quotes with credit to MMA Predictor is welcome.</p>
          </Section>

          <Section title="6. Intellectual property">
            <p>
              The site's design, code, models, text and original analysis are © MMA Predictor, all rights reserved. Facts and data from third-party
              sources remain subject to their own terms; Wikipedia material is available under CC BY-SA 4.0 and World Bank data under CC BY 4.0. The
              history of closing odds behind the fight picks comes from{" "}
              <a href="https://github.com/nlbair/ufc-data" target="_blank" rel="noopener noreferrer">UFC Data</a> by Noah Bair, used under{" "}
              <a href="https://creativecommons.org/licenses/by/4.0/" target="_blank" rel="noopener noreferrer">CC BY 4.0</a>. All credits are on{" "}
              <Link to="/sources">Data Sources</Link>. Trademarks belong to their owners.
            </p>
          </Section>

          <Section title="7. Copyright and content concerns">
            <p>
              If you believe something on the site infringes your rights or is inaccurate about you, email <Mail /> with the page address and a
              description of the issue. We will review it promptly and remove or correct material where appropriate.
            </p>
          </Section>

          <Section title="8. Disclaimer of warranties">
            <p>
              THE SITE AND ALL CONTENT ARE PROVIDED "AS IS" AND "AS AVAILABLE", WITHOUT WARRANTIES OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING
              WARRANTIES OF ACCURACY, MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NON-INFRINGEMENT. WE DO NOT WARRANT THAT THE SITE WILL BE
              AVAILABLE, ERROR-FREE OR SECURE.
            </p>
          </Section>

          <Section title="9. Limitation of liability">
            <p>
              TO THE FULLEST EXTENT PERMITTED BY LAW, MMA PREDICTOR AND ITS OPERATOR WILL NOT BE LIABLE FOR ANY INDIRECT, INCIDENTAL, SPECIAL,
              CONSEQUENTIAL OR PUNITIVE DAMAGES, OR FOR ANY LOSS OF MONEY, PROFITS, DATA OR GOODWILL (INCLUDING ANY BETTING OR GAMBLING LOSSES),
              ARISING FROM OR RELATED TO YOUR USE OF, OR RELIANCE ON, THE SITE OR ITS CONTENT. OUR TOTAL LIABILITY FOR ANY CLAIM RELATING TO THE SITE
              IS LIMITED TO ONE HUNDRED US DOLLARS (US$100). Some jurisdictions do not allow certain limitations, so some of these may not apply to
              you.
            </p>
          </Section>

          <Section title="10. Indemnity">
            <p>
              You agree to indemnify and hold harmless MMA Predictor and its operator from any claims, losses or expenses (including reasonable legal
              fees) arising from your misuse of the site or your breach of these terms.
            </p>
          </Section>

          <Section title="11. Changes, availability and termination">
            <p>
              We may change, suspend or discontinue any part of the site at any time, and may update these terms; the date above shows the latest
              version, and continuing to use the site means you accept the updated terms.
            </p>
          </Section>

          <Section title="12. Governing law and disputes">
            <p>
              These terms and any dispute about the site are governed by the laws of the State of Alabama, United States, without regard to its
              conflict-of-law rules. Any claim must be brought in the state or federal courts located in Alabama, and you and we consent to their
              jurisdiction. Before filing any claim, you agree to first contact us at <Mail /> and try in good faith to resolve the issue informally
              for at least 30 days. Any claim relating to the site must be brought within one year after it arises, to the extent the law allows.
              Nothing in this section limits rights you have under the mandatory consumer-protection laws of the place where you live.
            </p>
          </Section>

          <Section title="13. General">
            <p>
              If any part of these terms is found unenforceable, the rest remains in effect. These terms are the entire agreement between you and us
              about the site. Questions: <Mail />. See also the <Link to="/privacy">Privacy Policy</Link>.
            </p>
          </Section>
        </div>
      </Card>
    </>
  );
}

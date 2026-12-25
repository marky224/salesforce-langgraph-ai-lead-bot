/**
 * ProcessWebChatLeadTest: tests for ProcessWebChatLead, the action the
 * Agentforce agent calls for every web chat lead.
 *
 * Test leads use LeadSource 'Other', so the record-triggered Flow (which only
 * picks up 'Web Chat' leads) never starts and no agent runs during a test.
 */
@isTest
private class ProcessWebChatLeadTest {

    // -------------------------------------------------------------------
    // Helpers
    // -------------------------------------------------------------------

    private static Lead newLead(String key, String budget, String timeline) {
        return new Lead(
            FirstName = 'Test',
            LastName = key,
            Company = key + ' Corp',
            Email = key.toLowerCase() + '@example.com',
            LeadSource = 'Other',
            Status = 'Open - Not Contacted',
            Budget_Range__c = budget,
            Timeline__c = timeline,
            Pain_Points__c = 'Manual data entry',
            Company_Size__c = '51-200',
            Description = 'Original notes'
        );
    }

    private static ProcessWebChatLead.ProcessRequest request(Id leadId, Decimal score) {
        ProcessWebChatLead.ProcessRequest req = new ProcessWebChatLead.ProcessRequest();
        req.leadId = leadId;
        req.leadScore = score;
        return req;
    }

    private static ProcessWebChatLead.ProcessResult process(Id leadId, Decimal score) {
        List<ProcessWebChatLead.ProcessResult> results = ProcessWebChatLead.processLead(
            new List<ProcessWebChatLead.ProcessRequest>{ request(leadId, score) });
        System.assertEquals(1, results.size(), 'One request gives one result');
        return results[0];
    }

    private static void assertSucceeded(ProcessWebChatLead.ProcessResult result) {
        System.assertEquals(true, result.success, 'Error: ' + result.errorMessage);
        System.assertEquals(null, result.errorMessage);
    }

    private static Lead reload(Id leadId) {
        return [SELECT Rating, Status, Description FROM Lead WHERE Id = :leadId];
    }

    private static List<Task> openTasks(Id leadId) {
        return [SELECT Subject, Description, Priority, ActivityDate
                FROM Task WHERE WhoId = :leadId AND Status = 'Not Started'
                ORDER BY ActivityDate];
    }

    private static Task emailDraft(Id leadId) {
        return [SELECT Subject, Description, Type, ActivityDate
                FROM Task WHERE WhoId = :leadId AND Status = 'Completed'];
    }

    private static Decimal amountOf(ProcessWebChatLead.ProcessResult result) {
        return [SELECT Amount FROM Opportunity WHERE Id = :result.opportunityId].Amount;
    }

    private static Integer opportunityCount(String key) {
        return [SELECT COUNT() FROM Opportunity WHERE Name LIKE :(key + ' Corp%')];
    }

    // -------------------------------------------------------------------
    // One full run per rating
    // -------------------------------------------------------------------

    @isTest
    static void hotLead_getsEveryStep() {
        Lead ld = newLead('Hotlead', '$100K+', 'Immediate');
        insert ld;

        Test.startTest();
        ProcessWebChatLead.ProcessResult result = process(ld.Id, 85);
        Test.stopTest();

        assertSucceeded(result);
        System.assertEquals('Hot', result.rating);
        System.assertEquals(3, result.taskCount);
        System.assertEquals(true, result.emailDrafted);
        System.assertEquals(true, result.opportunityCreated);

        Lead updated = reload(ld.Id);
        System.assertEquals('Hot', updated.Rating);
        System.assertEquals('Working - Contacted', updated.Status);
        System.assert(updated.Description.startsWith('Original notes'), 'Existing notes are kept');
        System.assert(updated.Description.contains('Lead score: 85. Rating: Hot.'), updated.Description);

        List<Task> tasks = openTasks(ld.Id);
        System.assertEquals(3, tasks.size());
        System.assert(tasks[0].Subject.startsWith('Call Test Hotlead'), tasks[0].Subject);
        System.assert(tasks[0].Description.contains('Manual data entry'), tasks[0].Description);
        System.assertEquals('High', tasks[0].Priority);
        System.assertEquals(Date.today().addDays(1), tasks[0].ActivityDate);
        System.assertEquals('Send Case Study to Test Hotlead', tasks[1].Subject);
        System.assertEquals('Normal', tasks[1].Priority);
        System.assertEquals(Date.today().addDays(2), tasks[1].ActivityDate);
        System.assertEquals('Schedule Demo for Test Hotlead at Hotlead Corp', tasks[2].Subject);
        System.assertEquals('High', tasks[2].Priority);
        System.assertEquals(Date.today().addDays(3), tasks[2].ActivityDate);

        Task email = emailDraft(ld.Id);
        System.assertEquals('Email', email.Type);
        System.assert(email.Description.contains('Hi Test,'), email.Description);
        System.assert(email.Description.contains('Manual data entry'), email.Description);
        System.assert(email.Description.contains('schedule a brief call'), email.Description);

        Opportunity opp = [SELECT Name, Amount, StageName, LeadSource, CloseDate
                           FROM Opportunity WHERE Id = :result.opportunityId];
        System.assert(opp.Name.startsWith('Hotlead Corp'), opp.Name);
        System.assertEquals(150000, opp.Amount);
        System.assertEquals('Qualification', opp.StageName);
        System.assertEquals('Web Chat', opp.LeadSource);
        System.assertEquals(Date.today().addMonths(1), opp.CloseDate);
        System.assert(result.summary.contains(result.opportunityId), result.summary);
    }

    @isTest
    static void warmLead_getsTwoTasksAndKeepsStatus() {
        Lead ld = newLead('Warmlead', 'Under $10K', '3-6 months');
        insert ld;

        Test.startTest();
        ProcessWebChatLead.ProcessResult result = process(ld.Id, 55);
        Test.stopTest();

        assertSucceeded(result);
        System.assertEquals('Warm', result.rating);
        System.assertEquals(2, result.taskCount);
        System.assertEquals(false, result.opportunityCreated);

        Lead updated = reload(ld.Id);
        System.assertEquals('Warm', updated.Rating);
        System.assertEquals('Open - Not Contacted', updated.Status, 'Only Hot leads change status');

        List<Task> tasks = openTasks(ld.Id);
        System.assertEquals(2, tasks.size());
        System.assertEquals('Normal', tasks[0].Priority, 'The call is High priority only for Hot leads');
        System.assert(emailDraft(ld.Id).Description.contains('review a relevant case study'));
    }

    @isTest
    static void coldLead_getsOneTask() {
        Lead ld = newLead('Coldlead', 'Under $10K', 'Just exploring');
        insert ld;

        Test.startTest();
        ProcessWebChatLead.ProcessResult result = process(ld.Id, 20);
        Test.stopTest();

        assertSucceeded(result);
        System.assertEquals('Cold', result.rating);
        System.assertEquals(1, result.taskCount);
        System.assertEquals(true, result.emailDrafted);
        System.assertEquals('Cold', reload(ld.Id).Rating);
        System.assertEquals(1, openTasks(ld.Id).size());
        System.assert(emailDraft(ld.Id).Description.contains('learn more about our solutions'));
    }

    // -------------------------------------------------------------------
    // Edges of the score bands
    // -------------------------------------------------------------------

    @isTest
    static void ratingAndTasksChangeAt40And70() {
        Map<Integer, String> expected = new Map<Integer, String>{
            39 => 'Cold', 40 => 'Warm', 69 => 'Warm', 70 => 'Hot'
        };
        Map<String, Integer> taskCounts = new Map<String, Integer>{ 'Cold' => 1, 'Warm' => 2, 'Hot' => 3 };
        List<Lead> leads = new List<Lead>();
        for (Integer score : expected.keySet()) {
            leads.add(newLead('Band' + score, 'Under $10K', 'Immediate'));
        }
        insert leads;

        Test.startTest();
        Integer i = 0;
        for (Integer score : expected.keySet()) {
            ProcessWebChatLead.ProcessResult result = process(leads[i++].Id, score);
            System.assertEquals(expected.get(score), result.rating, 'Score ' + score);
            System.assertEquals(taskCounts.get(result.rating), result.taskCount, 'Score ' + score);
        }
        Test.stopTest();
    }

    @isTest
    static void opportunityNeedsAScoreOf80() {
        Lead below = newLead('Seventynine', '$100K+', 'Immediate');
        Lead at = newLead('Eighty', '$100K+', 'Immediate');
        insert new List<Lead>{ below, at };

        Test.startTest();
        ProcessWebChatLead.ProcessResult belowResult = process(below.Id, 79);
        ProcessWebChatLead.ProcessResult atResult = process(at.Id, 80);
        Test.stopTest();

        System.assertEquals(false, belowResult.opportunityCreated);
        System.assertEquals(null, belowResult.opportunityId);
        System.assert(belowResult.summary.contains('score below 80'), belowResult.summary);
        System.assertEquals(0, opportunityCount('Seventynine'));
        System.assertEquals(true, atResult.opportunityCreated);
        System.assertEquals(1, opportunityCount('Eighty'));
    }

    // -------------------------------------------------------------------
    // Opportunity details
    // -------------------------------------------------------------------

    @isTest
    static void noOpportunityForASmallOrMissingBudget() {
        Lead small = newLead('Smallbudget', 'Under $10K', 'Immediate');
        Lead missing = newLead('Nobudget', null, 'Immediate');
        insert new List<Lead>{ small, missing };

        Test.startTest();
        ProcessWebChatLead.ProcessResult smallResult = process(small.Id, 95);
        ProcessWebChatLead.ProcessResult missingResult = process(missing.Id, 95);
        Test.stopTest();

        assertSucceeded(smallResult);
        System.assertEquals(false, smallResult.opportunityCreated);
        System.assert(smallResult.summary.contains('budget below 50K'), smallResult.summary);
        assertSucceeded(missingResult);
        System.assertEquals(false, missingResult.opportunityCreated);
        System.assertEquals(0, opportunityCount('Smallbudget') + opportunityCount('Nobudget'));
    }

    @isTest
    static void opportunityNeedsABudgetOf50K() {
        Lead below = newLead('Tentofifty', '$10K-$50K', 'Immediate');
        Lead middle = newLead('Fiftytohundred', '$50K-$100K', 'Immediate');
        Lead top = newLead('Overhundred', '$100K+', 'Immediate');
        insert new List<Lead>{ below, middle, top };

        Test.startTest();
        ProcessWebChatLead.ProcessResult belowResult = process(below.Id, 90);
        ProcessWebChatLead.ProcessResult middleResult = process(middle.Id, 90);
        ProcessWebChatLead.ProcessResult topResult = process(top.Id, 90);
        Test.stopTest();

        assertSucceeded(belowResult);
        System.assertEquals(false, belowResult.opportunityCreated);
        System.assert(belowResult.summary.contains('budget below 50K'), belowResult.summary);
        System.assertEquals(0, opportunityCount('Tentofifty'));
        System.assertEquals(75000, amountOf(middleResult));
        System.assertEquals(150000, amountOf(topResult));
    }

    @isTest
    static void closeDateFollowsTheTimeline() {
        Map<String, Integer> months = new Map<String, Integer>{
            'Immediate' => 1, '1-3 months' => 2, '3-6 months' => 4,
            '6+ months' => 7, 'Just exploring' => 3
        };
        List<String> timelines = new List<String>(months.keySet());
        List<Lead> leads = new List<Lead>();
        for (Integer i = 0; i < timelines.size(); i++) {
            leads.add(newLead('Timeline' + i, '$100K+', timelines[i]));
        }
        insert leads;

        Test.startTest();
        for (Integer i = 0; i < timelines.size(); i++) {
            ProcessWebChatLead.ProcessResult result = process(leads[i].Id, 90);
            Opportunity opp = [SELECT CloseDate FROM Opportunity WHERE Id = :result.opportunityId];
            System.assertEquals(Date.today().addMonths(months.get(timelines[i])), opp.CloseDate, timelines[i]);
        }
        Test.stopTest();
    }

    // -------------------------------------------------------------------
    // Missing data and errors
    // -------------------------------------------------------------------

    @isTest
    static void missingAnswersGetFallbackText() {
        Lead ld = new Lead(LastName = 'Bareminimum', Company = 'Bareminimum Corp', LeadSource = 'Other');
        insert ld;

        Test.startTest();
        ProcessWebChatLead.ProcessResult result = process(ld.Id, 75);
        Test.stopTest();

        assertSucceeded(result);
        List<Task> tasks = openTasks(ld.Id);
        System.assert(tasks[0].Subject.startsWith('Call Bareminimum'), tasks[0].Subject);
        System.assert(tasks[0].Description.contains('Not captured'), tasks[0].Description);
        System.assert(tasks[1].Description.contains('Size: Unknown. Budget: Unknown'), tasks[1].Description);
        System.assert(tasks[2].Description.contains('Timeline: Unknown'), tasks[2].Description);
        String email = emailDraft(ld.Id).Description;
        System.assert(email.contains('Hi there,'), email);
        System.assert(email.contains('your business challenges'), email);
        System.assert(!email.contains('null'), email);
        System.assert(!reload(ld.Id).Description.contains('null'));
    }

    @isTest
    static void unknownLead_reportsAnErrorAndTheRestStillRun() {
        Lead gone = newLead('Deleted', '$100K+', 'Immediate');
        Lead kept = newLead('Kept', 'Under $10K', 'Immediate');
        insert new List<Lead>{ gone, kept };
        delete gone;

        Test.startTest();
        List<ProcessWebChatLead.ProcessResult> results = ProcessWebChatLead.processLead(
            new List<ProcessWebChatLead.ProcessRequest>{ request(gone.Id, 90), request(kept.Id, 50) });
        Test.stopTest();

        System.assertEquals(2, results.size());
        System.assertEquals(false, results[0].success);
        System.assertNotEquals(null, results[0].errorMessage);
        System.assert(results[0].summary.startsWith('Error: '), results[0].summary);
        System.assertEquals(0, results[0].taskCount);
        System.assertEquals(false, results[0].emailDrafted);
        System.assertEquals(0, opportunityCount('Deleted'));
        assertSucceeded(results[1]);
        System.assertEquals('Warm', results[1].rating);
        System.assertEquals(2, openTasks(kept.Id).size());
    }
}

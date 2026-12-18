// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

/**
 * @title FairHousingGovernance
 * @notice Permissioned EVM smart contract (e.g., Hyperledger Besu / QBFT) enforcing
 *         immutable audit trails, on-chain fairness invariants, sentiment-triggered
 *         audits, and verifiable appeal outcomes for FairChain-MAS.
 * @dev Zero PII is stored on-chain; only salted SHA-256 hashes, Merkle roots, and
 *      scaled fixed-point fairness metrics (basis points, 10000 = 1.0000) are persisted.
 */
contract FairHousingGovernance {
    uint256 public constant BPS_SCALE = 10000;

    address public governanceAdmin;
    uint256 public maxDemographicParityBps;   // e.g., 500 = 0.0500
    uint256 public maxEqualizedOppBps;        // e.g., 500 = 0.0500
    uint256 public maxSentimentGapBps;        // e.g., 1200 = 0.1200
    bytes32 public activePolicyHash;

    mapping(address => bool) public authorizedAgents;
    mapping(address => bool) public oversightAuditors;

    struct AllocationBatch {
        uint256 roundId;
        bytes32 applicantsMerkleRoot;
        bytes32 allocationMerkleRoot;
        bytes32 policyHash;
        uint256 demographicParityBps;
        uint256 equalizedOppBps;
        uint256 sentimentGapBps;
        uint256 allocatedCount;
        uint256 timestamp;
        bool auditTriggered;
        address submittedBy;
    }

    struct AppealRecord {
        bytes32 appealIdHash;
        uint256 roundId;
        bytes32 rationaleHash;
        bool overturned;
        uint256 timestamp;
        address reviewedBy;
    }

    mapping(uint256 => AllocationBatch) public batches;
    mapping(bytes32 => AppealRecord) public appeals;
    uint256[] public committedRounds;

    event PolicyUpdated(
        bytes32 indexed newPolicyHash,
        uint256 maxDpBps,
        uint256 maxEoBps,
        uint256 maxPseBps
    );
    event BatchCommitted(
        uint256 indexed roundId,
        bytes32 allocationMerkleRoot,
        uint256 dpBps,
        uint256 eoBps,
        uint256 pseBps,
        bool auditTriggered
    );
    event SentimentAuditTriggered(
        uint256 indexed roundId,
        uint256 sentimentGapBps,
        bytes32 diagnosticsHash
    );
    event AppealRecorded(
        bytes32 indexed appealIdHash,
        uint256 indexed roundId,
        bool overturned,
        bytes32 rationaleHash
    );

    modifier onlyAdmin() {
        require(msg.sender == governanceAdmin, "Only governance admin");
        _;
    }

    modifier onlyAuthorizedAgent() {
        require(authorizedAgents[msg.sender], "Unauthorized agent");
        _;
    }

    constructor(
        bytes32 _initialPolicyHash,
        uint256 _maxDpBps,
        uint256 _maxEoBps,
        uint256 _maxPseBps
    ) {
        require(_maxDpBps <= BPS_SCALE && _maxEoBps <= BPS_SCALE, "Invalid threshold");
        governanceAdmin = msg.sender;
        activePolicyHash = _initialPolicyHash;
        maxDemographicParityBps = _maxDpBps;
        maxEqualizedOppBps = _maxEoBps;
        maxSentimentGapBps = _maxPseBps;
        authorizedAgents[msg.sender] = true;
    }

    function setAgentAuthorization(address agent, bool status) external onlyAdmin {
        authorizedAgents[agent] = status;
    }

    function setOversightAuditor(address auditor, bool status) external onlyAdmin {
        oversightAuditors[auditor] = status;
    }

    function updatePolicyParameters(
        bytes32 _newPolicyHash,
        uint256 _maxDpBps,
        uint256 _maxEoBps,
        uint256 _maxPseBps
    ) external onlyAdmin {
        require(_maxDpBps <= BPS_SCALE && _maxEoBps <= BPS_SCALE, "Invalid threshold");
        activePolicyHash = _newPolicyHash;
        maxDemographicParityBps = _maxDpBps;
        maxEqualizedOppBps = _maxEoBps;
        maxSentimentGapBps = _maxPseBps;
        emit PolicyUpdated(_newPolicyHash, _maxDpBps, _maxEoBps, _maxPseBps);
    }

    /**
     * @notice Atomically verifies fairness invariants and commits a round's Merkle roots.
     * @dev Reverts if DP or EO disparities exceed governance thresholds.
     */
    function commitAllocationBatch(
        uint256 roundId,
        bytes32 applicantsMerkleRoot,
        bytes32 allocationMerkleRoot,
        uint256 dpBps,
        uint256 eoBps,
        uint256 pseBps,
        uint256 allocatedCount,
        bytes32 sentimentDiagnosticsHash
    ) external onlyAuthorizedAgent {
        require(batches[roundId].timestamp == 0, "Round already committed");
        require(dpBps <= maxDemographicParityBps, "Invariant violation: DP exceeded");
        require(eoBps <= maxEqualizedOppBps, "Invariant violation: EO exceeded");

        bool triggerAudit = pseBps > maxSentimentGapBps;

        batches[roundId] = AllocationBatch({
            roundId: roundId,
            applicantsMerkleRoot: applicantsMerkleRoot,
            allocationMerkleRoot: allocationMerkleRoot,
            policyHash: activePolicyHash,
            demographicParityBps: dpBps,
            equalizedOppBps: eoBps,
            sentimentGapBps: pseBps,
            allocatedCount: allocatedCount,
            timestamp: block.timestamp,
            auditTriggered: triggerAudit,
            submittedBy: msg.sender
        });
        committedRounds.push(roundId);

        emit BatchCommitted(
            roundId,
            allocationMerkleRoot,
            dpBps,
            eoBps,
            pseBps,
            triggerAudit
        );

        if (triggerAudit) {
            emit SentimentAuditTriggered(roundId, pseBps, sentimentDiagnosticsHash);
        }
    }

    /**
     * @notice Logs an immutable hash of an appeal decision and rationale.
     */
    function recordAppealOutcome(
        bytes32 appealIdHash,
        uint256 roundId,
        bytes32 rationaleHash,
        bool overturned
    ) external onlyAuthorizedAgent {
        require(batches[roundId].timestamp != 0, "Round not committed");
        require(appeals[appealIdHash].timestamp == 0, "Appeal already recorded");

        appeals[appealIdHash] = AppealRecord({
            appealIdHash: appealIdHash,
            roundId: roundId,
            rationaleHash: rationaleHash,
            overturned: overturned,
            timestamp: block.timestamp,
            reviewedBy: msg.sender
        });

        emit AppealRecorded(appealIdHash, roundId, overturned, rationaleHash);
    }

    function getCommittedRoundCount() external view returns (uint256) {
        return committedRounds.length;
    }
}
